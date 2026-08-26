// SPDX-License-Identifier: GPL-2.0
/*
 * vgic_its_race_fuzz - KVM/arm64 ITS concurrency race stress harness
 *
 * Copyright (c) 2026 - vgic-its-race-fuzz project
 *
 * RATIONALE
 * ---------
 * CVE-2026-46316 (ITScape) was a use-after-free in vgic-its.c caused by
 * a missing lock around the ITE drain path when another CPU concurrently
 * processed ITS commands modifying the same ITT.  The fix added a missing
 * rwlock acquire, but the *class* of bug -- missing or insufficient
 * serialization across the multi-object ITS state machine -- is broader.
 *
 * This harness creates three orthogonal sources of mutation simultaneously:
 *
 *   Thread A  --  per-vCPU EnableLPIs toggling
 *     Calls gic_rdist_toggle_lpis() (added by this patchset) to repeatedly
 *     set/clear GICR_CTLR.EnableLPIs via KVM_DEV_ARM_VGIC_GRP_REDIST_REGS
 *     while vCPUs are running.  Races the LPI-enable path against ITE drain.
 *
 *   Thread B  --  randomised multi-ITS command traffic
 *     Two ITS instances receive a continuous stream of random ITS commands:
 *     MAPD/MAPC/MAPTI/MOVI/INV/DISCARD/CLEAR/INVALL/SYNC.  Intids are
 *     deliberately aliased between the two ITSes to exercise ITT collision
 *     handling inside the kernel.
 *
 *   Thread C  --  host-side memslot flag churn
 *     Repeatedly toggles KVM_MEM_LOG_DIRTY_PAGES on a memslot while IRQ
 *     delivery may be active.
 *
 * USAGE
 *   vgic_its_race_fuzz [duration_secs [vcpus [devs [events [colls [seed]]]]]]
 *
 * EXIT CODE
 *   0  -- duration elapsed without a detected harness failure
 *   1  -- setup/teardown error
 */

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <linux/sizes.h>

#include "kvm_util.h"
#include "processor.h"
#include "ucall_common.h"
#include "vgic.h"
#include "gic.h"
#include "gic_v3.h"
#include "gic_v3_its.h"

/* -------------------------------------------------------------------------
 * Tunables
 * ---------------------------------------------------------------------- */
#define DEFAULT_DURATION_SECS	60
#define DEFAULT_VCPUS		4
#define DEFAULT_DEVS		2
#define DEFAULT_EVENTS		16
#define DEFAULT_COLLS		4
#define DEFAULT_SEED		0xdeadbeefUL

#define MAX_VCPUS	8
#define MAX_DEVS	8
#define MAX_EVENTS	64
#define MAX_COLLS	16

#define GIC_LPI_OFFSET	8192

#ifndef GITS1_BASE_GPA
#define GITS1_BASE_GPA	(GITS_BASE_GPA + KVM_VGIC_V3_ITS_SIZE)
#endif

#define CHURN_MEMSLOT_IDX	10
#define CHURN_MEMSLOT_NPAGES	1

/* -------------------------------------------------------------------------
 * Shared data between host and guest (synced via sync_global_to_guest)
 * ---------------------------------------------------------------------- */
static struct fuzz_guest_data {
	u32	nr_vcpus;
	gpa_t	lpi_prop_tbl;
	gpa_t	lpi_pend_tbls;	/* one SZ_64K slot per vcpu, contiguous */
} guest_data;

static bool guest_stop;

/* -------------------------------------------------------------------------
 * Host-side globals
 * ---------------------------------------------------------------------- */
static struct kvm_vm	*vm;
static struct kvm_vcpu	**vcpus;
static int		 gic_fd;
static int		 its0_fd;
static int		 its1_fd;

static atomic_int  g_stop;
static atomic_int  g_error;

static int g_duration_secs;
static int g_nr_vcpus;
static int g_nr_devs;
static int g_nr_events;
static int g_nr_colls;
static unsigned long g_seed;

/* Command queue host virtual addresses */
static void *cmdq0_va;
static void *cmdq1_va;

/* ITS per-instance GPA layout */
static gpa_t its0_itt_base;
static gpa_t its1_itt_base;

/* GPA for the dirty-log churn memslot */
static gpa_t churn_gpa;

/* -------------------------------------------------------------------------
 * GPA allocator -- sequential 64K-aligned blocks
 * ---------------------------------------------------------------------- */
static gpa_t gpa_alloc_cursor;

static gpa_t alloc_gpa_64k(struct kvm_vm *v, int n64k)
{
	gpa_t ret = gpa_alloc_cursor;
	gpa_t bytes = (gpa_t)n64k * SZ_64K;

	vm_phy_pages_alloc(v, bytes / vm->page_size, gpa_alloc_cursor, 0);
	gpa_alloc_cursor += bytes;
	return ret;
}

/* -------------------------------------------------------------------------
 * LCG PRNG (per-thread)
 * ---------------------------------------------------------------------- */
static __thread uint64_t lcg_state;
static void lcg_seed_t(uint64_t s)  { lcg_state = s; }
static uint64_t lcg_next(void)
{
	lcg_state = lcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
	return lcg_state;
}
static uint32_t lcg_range(uint32_t lo, uint32_t hi)
{
	if (hi <= lo) return lo;
	return lo + (uint32_t)(lcg_next() % (hi - lo));
}

/* -------------------------------------------------------------------------
 * Guest code
 *
 * Reads nr_vcpus and LPI table GPAs from guest_data (synced from host),
 * initialises the GIC, enables LPIs, then spins on WFI until killed.
 * ---------------------------------------------------------------------- */
static void guest_code(void)
{
	u32 vcpuid = guest_get_vcpuid();

	gic_init(GIC_V3, guest_data.nr_vcpus);
	gic_rdist_enable_lpis(guest_data.lpi_prop_tbl, SZ_64K,
			      guest_data.lpi_pend_tbls + vcpuid * SZ_64K);
	GUEST_SYNC(0);
	while (!READ_ONCE(guest_stop))
		asm volatile("wfi" ::: "memory");
	GUEST_DONE();
}

/* -------------------------------------------------------------------------
 * vCPU runner thread
 * ---------------------------------------------------------------------- */
static void *vcpu_runner(void *arg)
{
	struct kvm_vcpu *vcpu = arg;

	for (;;) {
		struct ucall uc;

		vcpu_run(vcpu);
		switch (get_ucall(vcpu, &uc)) {
		case UCALL_SYNC:
			break;
		case UCALL_DONE:
			return NULL;
		case UCALL_ABORT:
			fprintf(stderr, "vcpu[%u]: GUEST_ASSERT: %s\n",
				vcpu->id, (char *)uc.args[0]);
			atomic_store(&g_error, 1);
			return NULL;
		default:
			break;
		}
		if (atomic_load(&g_stop))
			return NULL;
	}
}

/* -------------------------------------------------------------------------
 * Thread A: EnableLPIs toggling
 * ---------------------------------------------------------------------- */
static void *toggle_thread(void *arg)
{
	int vcpu_id = *(int *)arg;
	bool enable = true;

	lcg_seed_t(g_seed ^ (uint64_t)vcpu_id ^ 0x1111111111111111ULL);

	while (!atomic_load_explicit(&g_stop, memory_order_relaxed)) {
		gic_rdist_toggle_lpis(gic_fd, (u32)vcpu_id, enable);
		enable = !enable;

		if ((lcg_next() & 0xff) == 0) {
			struct timespec ts = { .tv_nsec = lcg_range(1000, 10000) };
			nanosleep(&ts, NULL);
		}
	}
	/* Leave LPIs enabled for clean teardown */
	gic_rdist_toggle_lpis(gic_fd, (u32)vcpu_id, true);
	return NULL;
}

/* -------------------------------------------------------------------------
 * Thread B: randomised ITS command traffic
 * ---------------------------------------------------------------------- */
static void send_random_cmd(void *cmdq_va, int its_idx)
{
	uint32_t op    = (uint32_t)(lcg_next() % 9);
	uint32_t dev   = lcg_range(0, (uint32_t)g_nr_devs);
	uint32_t ev    = lcg_range(0, (uint32_t)g_nr_events);
	uint32_t col   = lcg_range(0, (uint32_t)g_nr_colls);
	uint32_t vcpu  = lcg_range(0, (uint32_t)g_nr_vcpus);
	uint32_t intid = GIC_LPI_OFFSET +
			 (its_idx == 1 && (lcg_next() & 1)
			  ? ev % (g_nr_events / 2)
			  : ev + its_idx * g_nr_events);
	gpa_t itt = (its_idx == 0 ? its0_itt_base : its1_itt_base)
		     + (gpa_t)dev * SZ_64K;

	switch (op) {
	case 0: its_send_mapd_cmd(cmdq_va, dev, itt, SZ_64K, true);   break;
	case 1: its_send_mapc_cmd(cmdq_va, vcpu, col, true);           break;
	case 2: its_send_mapti_cmd(cmdq_va, dev, ev, col, intid);      break;
	case 3: its_send_movi_cmd(cmdq_va, dev, ev, col);              break;
	case 4: its_send_inv_cmd(cmdq_va, dev, ev);                    break;
	case 5: its_send_invall_cmd(cmdq_va, col);                     break;
	case 6: its_send_discard_cmd(cmdq_va, dev, ev);                break;
	case 7: its_send_clear_cmd(cmdq_va, dev, ev);                  break;
	case 8: its_send_sync_cmd(cmdq_va, vcpu);                      break;
	}
}

static void *cmd_thread(void *arg)
{
	(void)arg;
	lcg_seed_t(g_seed ^ 0xaaaaaaaaaaaaaaaaULL);

	while (!atomic_load_explicit(&g_stop, memory_order_relaxed)) {
		int its_idx = (int)(lcg_next() & 1);

		send_random_cmd(its_idx ? cmdq1_va : cmdq0_va, its_idx);

		if ((lcg_next() & 0x3f) == 0) {
			struct timespec ts = { .tv_nsec = lcg_range(500, 5000) };
			nanosleep(&ts, NULL);
		}
	}
	return NULL;
}

/* -------------------------------------------------------------------------
 * Thread C: memslot dirty-log churn
 * ---------------------------------------------------------------------- */
static void *memslot_thread(void *arg)
{
	(void)arg;
	bool dirty = false;

	lcg_seed_t(g_seed ^ 0x5555555555555555ULL);

	while (!atomic_load_explicit(&g_stop, memory_order_relaxed)) {
		/*
		 * vm_userspace_mem_region_add re-registers the slot with
		 * updated flags.  Toggling KVM_MEM_LOG_DIRTY_PAGES while
		 * IRQ delivery is active exercises the memslot modification
		 * path under concurrency.
		 */
		vm_userspace_mem_region_add(vm, VM_MEM_SRC_ANONYMOUS,
					    churn_gpa,
					    CHURN_MEMSLOT_IDX,
					    CHURN_MEMSLOT_NPAGES,
					    dirty ? KVM_MEM_LOG_DIRTY_PAGES : 0);
		dirty = !dirty;

		if ((lcg_next() & 0x7f) == 0) {
			struct timespec ts = { .tv_nsec = lcg_range(1000, 20000) };
			nanosleep(&ts, NULL);
		}
	}
	return NULL;
}

/* -------------------------------------------------------------------------
 * VM setup
 * ---------------------------------------------------------------------- */
static bool setup_vm(void)
{
	int i;
	gpa_t its0_coll_tbl, its0_dev_tbl, its0_cmdq;
	gpa_t its1_coll_tbl, its1_dev_tbl, its1_cmdq;

	/* Start GPA allocations well above the GIC MMIO windows */
	gpa_alloc_cursor = 0x10000000ULL;

	vcpus = malloc((size_t)g_nr_vcpus * sizeof(*vcpus));
	if (!vcpus) { perror("malloc vcpus"); return false; }

	vm = vm_create_with_vcpus((u32)g_nr_vcpus, guest_code, vcpus);
	TEST_ASSERT(vm, "vm_create_with_vcpus failed");

	/* GICv3 -- enough IRQ IDs for our LPI range */
	gic_fd = vgic_v3_setup(vm, (unsigned int)g_nr_vcpus,
				(u32)(GIC_LPI_OFFSET + 2 * g_nr_devs * g_nr_events));
	TEST_ASSERT(gic_fd >= 0, "vgic_v3_setup failed");

	/* LPI property + per-vCPU pending tables */
	guest_data.lpi_prop_tbl  = alloc_gpa_64k(vm, 1);
	guest_data.lpi_pend_tbls = alloc_gpa_64k(vm, g_nr_vcpus);
	guest_data.nr_vcpus      = (u32)g_nr_vcpus;

	/* ITS-0 data tables */
	its0_coll_tbl = alloc_gpa_64k(vm, 1);
	its0_dev_tbl  = alloc_gpa_64k(vm, 1);
	its0_cmdq     = alloc_gpa_64k(vm, 1);
	its0_itt_base = alloc_gpa_64k(vm, g_nr_devs);

	/* ITS-1 data tables */
	its1_coll_tbl = alloc_gpa_64k(vm, 1);
	its1_dev_tbl  = alloc_gpa_64k(vm, 1);
	its1_cmdq     = alloc_gpa_64k(vm, 1);
	its1_itt_base = alloc_gpa_64k(vm, g_nr_devs);

	/* Dirty-log churn memslot -- add after main allocations */
	churn_gpa = gpa_alloc_cursor;
	gpa_alloc_cursor += (gpa_t)CHURN_MEMSLOT_NPAGES * vm->page_size;
	vm_userspace_mem_region_add(vm, VM_MEM_SRC_ANONYMOUS,
				    churn_gpa, CHURN_MEMSLOT_IDX,
				    CHURN_MEMSLOT_NPAGES, 0);

	/* Create ITS instances */
	its0_fd = vgic_its_setup(vm);
	TEST_ASSERT(its0_fd >= 0, "vgic_its_setup (ITS-0) failed");

	its1_fd = vgic_its_setup_at(vm, GITS1_BASE_GPA);
	TEST_ASSERT(its1_fd >= 0, "vgic_its_setup_at (ITS-1) failed");

	/* Initialise ITS command queues */
	its_init(its0_coll_tbl, SZ_64K, its0_dev_tbl, SZ_64K,
		 its0_cmdq, SZ_64K);
	cmdq0_va = addr_gpa2hva(vm, its0_cmdq);

	its_init(its1_coll_tbl, SZ_64K, its1_dev_tbl, SZ_64K,
		 its1_cmdq, SZ_64K);
	cmdq1_va = addr_gpa2hva(vm, its1_cmdq);

	/* Initial device and collection mappings on both ITSes */
	for (i = 0; i < g_nr_devs; i++) {
		its_send_mapd_cmd(cmdq0_va, i,
				  its0_itt_base + (gpa_t)i * SZ_64K, SZ_64K, true);
		its_send_mapd_cmd(cmdq1_va, i,
				  its1_itt_base + (gpa_t)i * SZ_64K, SZ_64K, true);
	}
	for (i = 0; i < g_nr_colls; i++) {
		its_send_mapc_cmd(cmdq0_va, i % g_nr_vcpus, i, true);
		its_send_mapc_cmd(cmdq1_va, i % g_nr_vcpus, i, true);
	}

	/* Push guest_data (LPI table GPAs + nr_vcpus) to the guest */
	sync_global_to_guest(vm, guest_data);

	return true;
}

/* -------------------------------------------------------------------------
 * main
 * ---------------------------------------------------------------------- */
int main(int argc, char **argv)
{
	pthread_t vcpu_threads[MAX_VCPUS];
	pthread_t toggle_threads[MAX_VCPUS];
	int toggle_ids[MAX_VCPUS];
	pthread_t cmd_t, memslot_t;
	int i, ret = 0;
	time_t start, now;

	g_duration_secs = DEFAULT_DURATION_SECS;
	g_nr_vcpus      = DEFAULT_VCPUS;
	g_nr_devs       = DEFAULT_DEVS;
	g_nr_events     = DEFAULT_EVENTS;
	g_nr_colls      = DEFAULT_COLLS;
	g_seed          = DEFAULT_SEED;

	if (argc >= 2) g_duration_secs = atoi(argv[1]);
	if (argc >= 3) g_nr_vcpus      = atoi(argv[2]);
	if (argc >= 4) g_nr_devs       = atoi(argv[3]);
	if (argc >= 5) g_nr_events     = atoi(argv[4]);
	if (argc >= 6) g_nr_colls      = atoi(argv[5]);
	if (argc >= 7) g_seed          = strtoul(argv[6], NULL, 0);

	if (g_nr_vcpus  > MAX_VCPUS)  g_nr_vcpus  = MAX_VCPUS;
	if (g_nr_devs   > MAX_DEVS)   g_nr_devs   = MAX_DEVS;
	if (g_nr_events > MAX_EVENTS) g_nr_events = MAX_EVENTS;
	if (g_nr_colls  > MAX_COLLS)  g_nr_colls  = MAX_COLLS;

	printf("vgic_its_race_fuzz: duration=%ds vcpus=%d devs=%d "
	       "events=%d colls=%d seed=0x%lx\n",
	       g_duration_secs, g_nr_vcpus, g_nr_devs,
	       g_nr_events, g_nr_colls, g_seed);

	if (!setup_vm()) {
		fprintf(stderr, "VM setup failed\n");
		return 1;
	}

	/* Start vCPU threads */
	for (i = 0; i < g_nr_vcpus; i++) {
		if (pthread_create(&vcpu_threads[i], NULL, vcpu_runner, vcpus[i])) {
			perror("pthread_create vcpu"); ret = 1; goto stop;
		}
	}

	/* Thread A: toggle threads */
	for (i = 0; i < g_nr_vcpus; i++) {
		toggle_ids[i] = i;
		if (pthread_create(&toggle_threads[i], NULL, toggle_thread, &toggle_ids[i])) {
			perror("pthread_create toggle"); ret = 1; goto stop;
		}
	}

	/* Thread B: ITS command thread */
	if (pthread_create(&cmd_t, NULL, cmd_thread, NULL)) {
		perror("pthread_create cmd"); ret = 1; goto stop;
	}

	/* Thread C: memslot churn thread */
	if (pthread_create(&memslot_t, NULL, memslot_thread, NULL)) {
		perror("pthread_create memslot"); ret = 1; goto stop;
	}

	start = time(NULL);
	for (;;) {
		sleep(10);
		now = time(NULL);
		printf("[%4ds] still running...\n", (int)(now - start));
		fflush(stdout);
		if (atomic_load(&g_error)) {
			fprintf(stderr, "Fatal error in stress thread\n");
			ret = 1;
			break;
		}
		if ((now - start) >= g_duration_secs)
			break;
	}

stop:
	atomic_store(&g_stop, 1);

	for (i = 0; i < g_nr_vcpus; i++)
		pthread_join(toggle_threads[i], NULL);
	pthread_join(cmd_t, NULL);
	pthread_join(memslot_t, NULL);

	/*
	 * Signal guests to exit their WFI loop, then join vCPU threads.
	 */
	write_guest_global(vm, guest_stop, true);
	for (i = 0; i < g_nr_vcpus; i++)
		pthread_join(vcpu_threads[i], NULL);

	close(its0_fd);
	close(its1_fd);
	close(gic_fd);
	kvm_vm_free(vm);
	free(vcpus);

	if (ret == 0 && !atomic_load(&g_error))
		printf("vgic_its_race_fuzz: PASS\n");
	else
		printf("vgic_its_race_fuzz: FAIL\n");

	return (ret || atomic_load(&g_error)) ? 1 : 0;
}
