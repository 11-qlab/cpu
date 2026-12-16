#define _GNU_SOURCE
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <string.h>
#include <stdint.h>

int perf_open(uint32_t type, uint64_t config) {
    struct perf_event_attr pe;
    memset(&pe, 0, sizeof(pe));
    pe.type = type;
    pe.size = sizeof(pe);
    pe.config = config;
    pe.disabled = 1;
    pe.exclude_kernel = 1;
    pe.exclude_hv = 1;
    pe.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    return syscall(__NR_perf_event_open, &pe, 0, -1, -1, 0);
}

int perf_enable(int fd)  { return ioctl(fd, PERF_EVENT_IOC_ENABLE, 0); }
int perf_disable(int fd) { return ioctl(fd, PERF_EVENT_IOC_DISABLE, 0); }
int perf_reset(int fd)   { return ioctl(fd, PERF_EVENT_IOC_RESET, 0); }

uint64_t perf_read(int fd) {
    uint64_t buf[3] = {0};
    if (read(fd, buf, sizeof(buf)) < 0) return 0;
    return buf[0];
}

void perf_close(int fd) { if (fd >= 0) close(fd); }
