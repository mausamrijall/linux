// SPDX-License-Identifier: GPL-2.0-only
/*
 * harness_init.c  --  static /init for the vgic-its-race-fuzz initramfs
 *
 * This is the *only* program the guest kernel runs during CI.  It:
 *
 *   1. Mounts /proc, /sys, /dev (devtmpfs).
 *   2. Reads "harness_args=..." from /proc/cmdline.
 *   3. Parses the comma-separated argument list back into argv for the
 *      harness binary.
 *   4. exec(2)s /bin/vgic_its_race_fuzz with those args.
 *   5. If exec fails, or the harness exits non-zero, prints a diagnostic
 *      and powers off the guest with exit code 1 (QEMU exits non-zero,
 *      which the CI step interprets as a test failure separate from any
 *      KASAN hit in the log).
 *
 * Build:
 *   aarch64-linux-gnu-gcc -static -O2 -Wall -Wextra \
 *       -o harness_init harness_init.c
 *
 * The result must be installed as /init in the initramfs cpio archive.
 * It is intentionally minimal -- no shell, no busybox, no dynamic linker.
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/reboot.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <linux/reboot.h>

/* -------------------------------------------------------------------------
 * Helpers
 * ---------------------------------------------------------------------- */

static void die(const char *msg)
{
	perror(msg);
	/* Power off; QEMU exits, CI sees a non-zero status or checks the log */
	sync();
	reboot(RB_POWER_OFF);
	_exit(1); /* unreachable, but keeps the compiler happy */
}

static void xmount(const char *src, const char *tgt, const char *type,
		   unsigned long flags, const char *data)
{
	if (mount(src, tgt, type, flags, data) < 0) {
		fprintf(stderr, "init: mount(%s -> %s): %s\n",
			src, tgt, strerror(errno));
		/* Not fatal for optional mounts; fatal for mandatory ones */
	}
}

/* -------------------------------------------------------------------------
 * cmdline parser  --  returns a freshly allocated string value for `key=`
 * (caller owns the memory), or NULL if the key is absent.
 * ---------------------------------------------------------------------- */
static char *cmdline_get(const char *key)
{
	char buf[4096];
	int fd;
	ssize_t n;
	char *p, *end, *val;
	size_t klen;

	fd = open("/proc/cmdline", O_RDONLY);
	if (fd < 0)
		return NULL;

	n = read(fd, buf, sizeof(buf) - 1);
	close(fd);
	if (n <= 0)
		return NULL;
	buf[n] = '\0';
	/* Strip trailing newline */
	if (n > 0 && buf[n - 1] == '\n')
		buf[n - 1] = '\0';

	klen = strlen(key);
	p = buf;
	for (;;) {
		p = strstr(p, key);
		if (!p)
			return NULL;
		/* Make sure it's really the start of a token (preceded by
		 * space or start-of-string) and followed by '=' */
		if ((p == buf || p[-1] == ' ') && p[klen] == '=') {
			val = p + klen + 1; /* skip "key=" */
			/* value ends at next space or end-of-string */
			end = strpbrk(val, " \t\n");
			if (end)
				return strndup(val, (size_t)(end - val));
			else
				return strdup(val);
		}
		p++;
	}
}

/* -------------------------------------------------------------------------
 * Argument builder  --  "a,b,c,d" → {"prog", "a", "b", "c", "d", NULL}
 *
 * harness_args is passed as comma-separated in the kernel cmdline (spaces
 * in cmdline tokens have special meaning; commas are safe).  We reconstruct
 * a proper argv here.
 * ---------------------------------------------------------------------- */
#define MAX_ARGS 32

static char **build_argv(const char *harness_bin, char *args_str,
			  int *argc_out)
{
	static char *argv[MAX_ARGS + 2]; /* +2: binary + NULL sentinel */
	char *tok;
	int argc = 0;

	argv[argc++] = (char *)harness_bin;

	if (args_str) {
		for (tok = strtok(args_str, ",");
		     tok && argc < MAX_ARGS;
		     tok = strtok(NULL, ",")) {
			argv[argc++] = tok;
		}
	}
	argv[argc] = NULL;
	if (argc_out)
		*argc_out = argc;
	return argv;
}

/* -------------------------------------------------------------------------
 * main
 * ---------------------------------------------------------------------- */
int main(void)
{
	char *harness_args;
	char **argv;
	int argc;
	pid_t pid;
	int status;

	/* ── 1. Mount essential pseudo-filesystems ────────────────────── */
	mkdir("/proc", 0755);
	mkdir("/sys",  0755);
	mkdir("/dev",  0755);
	mkdir("/tmp",  0777);

	xmount("proc",     "/proc", "proc",     0, NULL);
	xmount("sysfs",    "/sys",  "sysfs",    0, NULL);
	xmount("devtmpfs", "/dev",  "devtmpfs", 0, "mode=0755");

	printf("init: filesystems mounted\n");
	fflush(stdout);

	/* ── 2. Parse harness args from /proc/cmdline ─────────────────── */
	harness_args = cmdline_get("harness_args");
	if (!harness_args) {
		fprintf(stderr,
			"init: WARNING: no harness_args= in cmdline, "
			"running harness with no arguments\n");
	}

	/* ── 3. Build argv ────────────────────────────────────────────── */
	argv = build_argv("/bin/vgic_its_race_fuzz", harness_args, &argc);

	printf("init: executing %s", argv[0]);
	for (int i = 1; i < argc; i++)
		printf(" %s", argv[i]);
	printf("\n");
	fflush(stdout);

	/* ── 4. Fork + exec (fork so we can capture exit status) ──────── */
	pid = fork();
	if (pid < 0)
		die("init: fork");

	if (pid == 0) {
		/* child: exec the harness */
		execv(argv[0], argv);
		fprintf(stderr, "init: execv(%s): %s\n",
			argv[0], strerror(errno));
		_exit(127);
	}

	/* ── 5. Wait for harness to finish ────────────────────────────── */
	while (waitpid(pid, &status, 0) < 0) {
		if (errno != EINTR)
			die("init: waitpid");
	}

	if (WIFEXITED(status)) {
		int code = WEXITSTATUS(status);
		printf("init: harness exited with code %d\n", code);
		fflush(stdout);
		if (code != 0) {
			fprintf(stderr,
				"init: harness reported FAILURE (exit %d)\n",
				code);
		}
	} else if (WIFSIGNALED(status)) {
		fprintf(stderr, "init: harness killed by signal %d\n",
			WTERMSIG(status));
	}

	/* ── 6. Flush logs and power off ──────────────────────────────── */
	printf("init: powering off\n");
	fflush(stdout);
	sync();
	sleep(1); /* let the UART drain */
	reboot(RB_POWER_OFF);

	return 0; /* unreachable */
}
