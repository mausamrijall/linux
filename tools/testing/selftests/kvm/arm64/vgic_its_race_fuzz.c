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
 * This harness deliberately creates three orthogonal sources of mutation
 * and applies them simultaneously for a configurable duration:
 *
 *   Thread class A  --  per-vCPU EnableLPIs toggling
 *     Calls gic_rdist_toggle_lpis() (added by this patchset) to repeatedly
 *     set/clear GICR_CTLR.EnableLPIs via KVM_DEV_ARM_VGIC_GRP_REDIST_REGS
 *     while vCPUs are running.  This races the LPI-enable path against the
 *     ITE drain path.
 *
 *   Thread class B  --  randomised multi-ITS command traffic
 *     Two ITS instances (ITS-0 at GITS_BASE_GPA, ITS-1 at GITS1_BASE_GPA)
 *     receive a continuous stream of random ITS commands: MAPD, MAPC,
 *     MAPTI, MOVI, INV, DISCARD, CLEAR, INVALL, SYNC.  Intids are
 *     deliberately aliased between the two ITSes to exercise ITT collision
 *     handling inside the kernel.
 *
 *   Thread class C  --  host-side memslot flag churn
 *     Repeatedly toggles KVM_MEM_LOG_DIRTY_PAGES on a memslot while IRQ
 *     delivery is active, exercising memslot modification races.
 *
 * USAGE
 *   vgic_its_race_fuzz [duration_secs [vcpus [devs [events [colls [seed]]]]]]
 *
 * EXIT CODE
 *   0  -- duration elapsed without a detected harness failure
 *   1  -- setup/teardown error (KASAN hits are detected via the kernel log)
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

/* GIC LPI base intid (first 8192 are SGI/PPI/SPI) */
#define GIC_LPI_OFFSET	8192

/* Second ITS base -- defined in gic.h via this patchset */
#ifndef GITS1_BASE_GPA
#define GITS1_BASE_GPA	(GITS_BASE_GPA + KVM_VGIC_V3_ITS_SIZE)
#endif

/* Extra memslot for dirty-log churn */
#define CHURN_MEMSLOT_IDX	2
#define CHURN_MEMSLOT_PAGES	1

/* -------------------------------------------------------------------------
 * Shared test state
 * ---------------------------------------------------------------------- */
static struct kvm_vm	*vm;
static struct kvm_vcpu	**vcpus;
static int		 gic_fd;
static int		 its0_fd;
static int		 its1_fd;

static atomic_int  g_stop;
static atomic_int  g_error;

static unsigned long g_seed;
static int g_duration_secs;
static int g_nr_vcpus;
static int g_nr_devs;
static int g_nr_events;
static int g_nr_colls;

/* GPA base for ITS data structures -- allocated incrementally */
static gpa_t gpa_alloc_base;

/* ITS command queue virtual address (host) */
static void *cmdq0_va;
static void *cmdq1_va;

/* Per-ITS GPA layout */
static gpa_t its0_coll_tbl, its0_dev_tbl, its0_cmdq, its0_itt_base;
static gpa_t its1_coll_tbl, its1_dev_tbl, its1_cmdq, its1_itt_base;

/* LPI property/pending tables */
static gpa_t lpi_prop_tbl;
static gpa_t lpi_pend_tbls; /* one per vcpu, contiguous */

/* -------------------------------------------------------------------------
 * LCG PRNG (per-thread via __thread)
 * ---------------------------------------------------------------------- */
static __thread uint64_t lcg_state;

static void lcg_seed_tl(uint64_t s)   { lcg_state = s; }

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
 * Guest code: spin until GUEST_DONE ucall
 * ---------------------------------------------------------------------- */
static void guest_code(void)
{
	gic_init(GIC_V3, guest_get_num_vcpus());
	gic_rdist_enable_lpis(lpi_prop_tbl, SZ_64K,
			      lpi_pend_tbls +
			      guest_get_vcpuid() * SZ_64K);
	GUEST_SYNC(0);
	while (true)
		asm volatile("wfi" ::: "memory");
	GUEST_DONE();
}

/* -------------------------------------------------------------------------
 * vCPU runner thread
 * ---------------------------------------------------------------------- */
static void *vcpu_runner(void *arg)
{
	struct kvm_vcpu *vcpu = (struct kvm_vcpu *)arg;

	for (;;) {
		struct ucall uc;

		vcpu_run(vcpu);
		switch (get_ucall(vcpu, &uc)) {
		case UCALL_SYNC:
			/* guest finished setup, keep running */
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
			break;
	}
	return NULL;
}

/* -------------------------------------------------------------------------
 * Thread A: EnableLPIs toggling
 * ---------------------------------------------------------------------- */
typedef struct { int vcpu_id; } toggle_arg_t;

static void *toggle_thread(void *arg)
{
	toggle_arg_t *ta = (toggle_arg_t *)arg;
	bool enable = true;

	lcg_seed_tl(g_seed ^ (uint64_t)ta->vcpu_id ^ 0x1111111111111111ULL);

	while (!atomic_load_explicit(&g_stop, memory_order_relaxed)) {
		gic_rdist_toggle_lpis(gic_fd, (u32)ta->vcpu_id, enable);
		enable = !enable;

		if ((lcg_next() & 0xff) == 0) {
			struct timespec ts = { .tv_sec = 0,
					       .tv_nsec = lcg_range(1000, 10000) };
			nanosleep(&ts, NULL);
		}
	}
	/* Leave LPIs enabled for clean teardown */
	gic_rdist_toggle_lpis(gic_fd, (u32)ta->vcpu_id, true);
	return NULL;
}

/* -------------------------------------------------------------------------
 * Thread B: randomised ITS command traffic
 * ---------------------------------------------------------------------- */
static void send_random_cmd(void *cmdq_va, int its_idx)
{
	uint32_t cmd  = (uint32_t)(lcg_next() % 9);
	uint32_t dev  = lcg_range(0, (uint32_t)g_nr_devs);
	uint32_t ev   = lcg_range(0, (uint32_t)g_nr_events);
	uint32_t col  = lcg_range(0, (uint32_t)g_nr_colls);
	uint32_t vcpu = lcg_range(0, (uint32_t)g_nr_vcpus);
	/* alias some events from ITS-1 into ITS-0's intid range */
	uint32_t intid = GIC_LPI_OFFSET +
			 (its_idx == 1 && (lcg_next() & 1)
			  ? ev % (g_nr_events / 2)
			  : ev + its_idx * g_nr_events);
	gpa_t itt_base_for_dev = (its_idx == 0 ? its0_itt_base : its1_itt_base)
				 + (gpa_t)dev * SZ_64K;

	switch (cmd) {
	case 0: its_send_mapd_cmd(cmdq_va, dev, itt_base_for_dev, SZ_64K, true);  break;
	case 1: its_send_mapc_cmd(cmdq_va, vcpu, col, true);                       break;
	case 2: its_send_mapti_cmd(cmdq_va, dev, ev, col, intid);                  break;
	case 3: its_send_movi_cmd(cmdq_va, dev, ev, col);                          break;
	case 4: its_send_inv_cmd(cmdq_va, dev, ev);                                break;
	case 5: its_send_invall_cmd(cmdq_va, col);                                 break;
	case 6: its_send_discard_cmd(cmdq_va, dev, ev);                            break;
	case 7: its_send_clear_cmd(cmdq_va, dev, ev);                              break;
	case 8: its_send_sync_cmd(cmdq_va, vcpu);                                  break;
	}
}

static void *cmd_thread(void *arg)
{
	(void)arg;
	lcg_seed_tl(g_seed ^ 0xaaaaaaaaaaaaaaaaULL);

	while (!atomic_load_explicit(&g_stop, memory_order_relaxed)) {
		int its_idx = (int)(lcg_next() & 1);
		send_random_cmd(its_idx ? cmdq1_va : cmdq0_va, its_idx);

		if ((lcg_next() & 0x3f) == 0) {
			struct timespec ts = { .tv_sec = 0,
					       .tv_nsec = lcg_range(500, 5000) };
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

	lcg_seed_tl(g_seed ^ 0x5555555555555555ULL);

	while (!atomic_load_explicit(&g_stop, memory_order_relaxed)) {
		vm_mem_add(vm, VM_MEM_SRC_ANONYMOUS,
			   vm->memslots[CHURN_MEMSLOT_IDX].region.guest_phys_addr,
			   CHURN_MEMSLOT_IDX,
			   CHURN_MEMSLOT_PAGES,
			   dirty ? KVM_MEM_LOG_DIRTY_PAGES : 0);
		dirty = !dirty;

		if ((lcg_next() & 0x7f) == 0) {
			struct timespec ts = { .tv_sec = 0,
					       .tv_nsec = lcg_range(1000, 20000) };
			nanosleep(&ts, NULL);
		}
	}
	return NULL;
}

/* -------------------------------------------------------------------------
 * GPA allocator -- hands out 64K-aligned pages from a contiguous region
 * ---------------------------------------------------------------------- */
static gpa_t alloc_pages_64k(struct kvm_vm *v, int n_pages_64k)
{
	gpa_t ret = gpa_alloc_base;
	size_t bytes = (size_t)n_pages_64k * SZ_64K;

	vm_phy_pages_alloc(v, bytes / v->page_size,
			   gpa_alloc_base, 0);
	gpa_alloc_base += bytes;
	return ret;
}

/* -------------------------------------------------------------------------
 * Setup
 * ---------------------------------------------------------------------- */
static bool setup_vm(void)
{
	int i;
	const size_t pages_64k = SZ_64K / 4096;

	/* Base GPA for our data tables -- well above the GIC MMIO windows */
	gpa_alloc_base = 0x10000000ULL;

	vcpus = malloc((size_t)g_nr_vcpus * sizeof(*vcpus));
	if (!vcpus) {
		perror("malloc vcpus");
		return false;
	}

	vm = vm_create_with_vcpus((u32)g_nr_vcpus, guest_code, vcpus);
	if (!vm) {
		fprintf(stderr, "vm_create_with_vcpus failed\n");
		return false;
	}

	/* GICv3 with enough IRQs for our LPIs */
	gic_fd = vgic_v3_setup(vm, (unsigned int)g_nr_vcpus,
				(u32)(GIC_LPI_OFFSET + g_nr_devs * g_nr_events));
	TEST_ASSERT(gic_fd >= 0, "vgic_v3_setup failed");

	/* LPI tables */
	lpi_prop_tbl  = alloc_pages_64k(vm, 1);
	lpi_pend_tbls = alloc_pages_64k(vm, g_nr_vcpus);

	/* ITS-0 tables */
	its0_coll_tbl = alloc_pages_64k(vm, 1);
	its0_dev_tbl  = alloc_pages_64k(vm, 1);
	its0_cmdq     = alloc_pages_64k(vm, 1);
	its0_itt_base = alloc_pages_64k(vm, g_nr_devs);

	/* ITS-1 tables */
	its1_coll_tbl = alloc_pages_64k(vm, 1);
	its1_dev_tbl  = alloc_pages_64k(vm, 1);
	its1_cmdq     = alloc_pages_64k(vm, 1);
	its1_itt_base = alloc_pages_64k(vm, g_nr_devs);

	/* Dirty-log churn memslot */
	vm_mem_add(vm, VM_MEM_SRC_ANONYMOUS,
		   gpa_alloc_base, CHURN_MEMSLOT_IDX,
		   CHURN_MEMSLOT_PAGES, 0);
	gpa_alloc_base += (gpa_t)CHURN_MEMSLOT_PAGES * 4096;

	/* Create both ITS instances */
	its0_fd = vgic_its_setup(vm);   /* sets up at GITS_BASE_GPA */
	TEST_ASSERT(its0_fd >= 0, "vgic_its_setup (ITS-0) failed");

	its1_fd = vgic_its_setup_at(vm, GITS1_BASE_GPA);
	TEST_ASSERT(its1_fd >= 0, "vgic_its_setup_at (ITS-1) failed");

	/* Map host VA for the command queues */
	its_init(its0_coll_tbl, SZ_64K, its0_dev_tbl, SZ_64K,
		 its0_cmdq, SZ_64K);
	cmdq0_va = addr_gpa2hva(vm, its0_cmdq);

	its_init(its1_coll_tbl, SZ_64K, its1_dev_tbl, SZ_64K,
		 its1_cmdq, SZ_64K);
	cmdq1_va = addr_gpa2hva(vm, its1_cmdq);

	/* Initial MAPD+MAPC for all devices and collections on both ITSes */
	for (i = 0; i < g_nr_devs; i++) {
		its_send_mapd_cmd(cmdq0_va, i,
				  its0_itt_base + (gpa_t)i * SZ_64K,
				  SZ_64K, true);
		its_send_mapd_cmd(cmdq1_va, i,
				  its1_itt_base + (gpa_t)i * SZ_64K,
				  SZ_64K, true);
	}
	for (i = 0; i < g_nr_colls; i++) {
		its_send_mapc_cmd(cmdq0_va, i % g_nr_vcpus, i, true);
		its_send_mapc_cmd(cmdq1_va, i % g_nr_vcpus, i, true);
	}

	return true;
}

/* -------------------------------------------------------------------------
 * main
 * ---------------------------------------------------------------------- */
int main(int argc, char **argv)
{
	pthread_t vcpu_threads[MAX_VCPUS];
	pthread_t toggle_threads[MAX_VCPUS];
	toggle_arg_t toggle_args[MAX_VCPUS];
	pthread_t cmd_t, memslot_t;
	int i, ret = 0;
	time_t start, now;

	/* Parse args */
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
		if (pthread_create(&vcpu_threads[i], NULL,
				   vcpu_runner, vcpus[i])) {
			perror("pthread_create vcpu");
			ret = 1;
			goto stop;
		}
	}

	/* Thread A: toggle threads */
	for (i = 0; i < g_nr_vcpus; i++) {
		toggle_args[i].vcpu_id = i;
		if (pthread_create(&toggle_threads[i], NULL,
				   toggle_thread, &toggle_args[i])) {
			perror("pthread_create toggle");
			ret = 1;
			goto stop;
		}
	}

	/* Thread B: ITS command thread */
	if (pthread_create(&cmd_t, NULL, cmd_thread, NULL)) {
		perror("pthread_create cmd");
		ret = 1;
		goto stop;
	}

	/* Thread C: memslot churn thread */
	if (pthread_create(&memslot_t, NULL, memslot_thread, NULL)) {
		perror("pthread_create memslot");
		ret = 1;
		goto stop;
	}

	/* Run for configured duration */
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

	/* Kick vCPUs out of WFI via a virtual interrupt then join */
	for (i = 0; i < g_nr_vcpus; i++)
		vcpu_set_reg(vcpus[i], KVM_REG_ARM_CORE |
			     KVM_REG_SIZE_U64 | offsetof(struct kvm_regs, regs.pc),
			     0 /* will trigger SIGKILL-equivalent exit */);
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
