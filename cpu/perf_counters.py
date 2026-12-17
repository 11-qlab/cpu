import _env  # noqa: F401
"""Minimal perf_event_open wrapper -- pure ctypes, no compiler needed.

Path B needs hardware counters captured alongside each latency label. The
usual route is a C shim, but this box has no gcc, so the syscall is issued
directly through libc.

Requires /proc/sys/kernel/perf_event_paranoid <= 2 for per-process counting.
Self-monitoring (pid=0, cpu=-1) is permitted even at paranoid=2.
"""
import ctypes
import ctypes.util
import os
import struct

# perf_event_open syscall numbers
_SYSCALL = {'x86_64': 298, 'aarch64': 241, 'arm64': 241}

PERF_TYPE_HARDWARE = 0
PERF_TYPE_SOFTWARE = 1

HW = {
    'cycles': 0,
    'instructions': 1,
    'cache_references': 2,
    'cache_misses': 3,
    'branch_instructions': 4,
    'branch_misses': 5,
    'bus_cycles': 6,
}
SW = {
    'task_clock_ms': 1,
    'page_faults': 2,
    'context_switches': 3,
    'cpu_migrations': 4,
}

PERF_EVENT_IOC_ENABLE = 0x2400
PERF_EVENT_IOC_DISABLE = 0x2401
PERF_EVENT_IOC_RESET = 0x2403

_ATTR_SIZE = 128
_OFF_TYPE = 0
_OFF_SIZE = 4
_OFF_CONFIG = 8
_OFF_FLAGS = 40
_FLAG_DISABLED = 1 << 0
_FLAG_EXCLUDE_KERNEL = 1 << 5
_FLAG_EXCLUDE_HV = 1 << 6

_libc = ctypes.CDLL(ctypes.util.find_library('c'), use_errno=True)


def _arch():
    m = os.uname().machine
    return {'AMD64': 'x86_64', 'x86_64': 'x86_64',
            'aarch64': 'aarch64', 'arm64': 'arm64'}.get(m, m)


def available() -> tuple[str, str]:
    """('full' | 'software_only' | 'blocked', reason).

    Three distinct states matter for Path B:
      full            hardware PMU counters open AND actually increment
      software_only   hw events refused, but software counters work
      opens_but_zero  hw events open and then read 0 forever -- a VM without
                      PMU passthrough. Looks identical to `full` to any check
                      that only tries to open the event, which is how a real
                      run produced 400 labels with all-zero counters.
      blocked         syscall or sysctl refuses entirely
    """
    try:
        with open('/proc/sys/kernel/perf_event_paranoid') as f:
            paranoid = int(f.read().strip())
    except OSError as e:
        return 'blocked', f'cannot read perf_event_paranoid: {e}'
    if paranoid > 2:
        return 'blocked', f'perf_event_paranoid={paranoid} (need <= 2)'
    arch = _arch()
    if arch not in _SYSCALL:
        return 'blocked', f'unsupported arch {arch!r}'

    try:
        fd = _open(PERF_TYPE_HARDWARE, HW['cycles'])
    except OSError as hw_err:
        try:
            fd = _open(PERF_TYPE_SOFTWARE, SW['task_clock_ms'])
            os.close(fd)
        except OSError as sw_err:
            return 'blocked', (f'perf_event_open refused: hw={hw_err}, '
                               f'sw={sw_err}')
        return 'software_only', (
            f'no PMU in this guest (hw cycles -> {hw_err}); software '
            f'counters work but cache-misses/IPC are unavailable, so Path B '
            f'cannot be validated here')

    # Opening the event is NOT proof that it counts. On a VM without PMU
    # passthrough the kernel accepts perf_event_open and then reports 0
    # forever, so an open-only preflight reports FULL on a machine where every
    # counter is dead. Verify the counter actually increments.
    os.close(fd)
    cycles = _count_during_busy_loop(PERF_TYPE_HARDWARE, HW['cycles'])
    if cycles == 0:
        return 'opens_but_zero', (
            'perf_event_open succeeds but the cycles counter never increments '
            '(read 0 after a busy loop). The PMU is not exposed to this guest, '
            'so hardware counters are unusable even though opening them is '
            'permitted. Do not trust an open-only check here.')
    return 'full', f'ok (paranoid={paranoid}, arch={arch}, cycles counted)'


def _count_during_busy_loop(etype: int, config: int) -> int:
    """Open, enable, burn some cycles, disable, read. Returns the count."""
    fd = _open(etype, config)
    try:
        _libc.ioctl(ctypes.c_int(fd), ctypes.c_ulong(PERF_EVENT_IOC_RESET),
                    ctypes.c_int(0))
        _libc.ioctl(ctypes.c_int(fd), ctypes.c_ulong(PERF_EVENT_IOC_ENABLE),
                    ctypes.c_int(0))
        x = 0
        for i in range(200_000):
            x += i * i
        _libc.ioctl(ctypes.c_int(fd), ctypes.c_ulong(PERF_EVENT_IOC_DISABLE),
                    ctypes.c_int(0))
        v = ctypes.c_uint64(0)
        n = _libc.read(ctypes.c_int(fd), ctypes.byref(v), ctypes.c_size_t(8))
        return int(v.value) if n == 8 else 0
    finally:
        os.close(fd)


def _open(etype: int, config: int) -> int:
    buf = bytearray(_ATTR_SIZE)
    struct.pack_into('<I', buf, _OFF_TYPE, etype)
    struct.pack_into('<I', buf, _OFF_SIZE, _ATTR_SIZE)
    struct.pack_into('<Q', buf, _OFF_CONFIG, config)
    flags = _FLAG_DISABLED | _FLAG_EXCLUDE_KERNEL | _FLAG_EXCLUDE_HV
    struct.pack_into('<Q', buf, _OFF_FLAGS, flags)

    arr = (ctypes.c_char * _ATTR_SIZE).from_buffer(buf)
    fd = _libc.syscall(ctypes.c_long(_SYSCALL[_arch()]),
                       ctypes.c_void_p(ctypes.addressof(arr)),
                       ctypes.c_int(0),      # pid: self
                       ctypes.c_int(-1),     # cpu: any
                       ctypes.c_int(-1),     # group_fd
                       ctypes.c_ulong(0))    # flags
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return fd


class CounterGroup:
    """Counters opened once, reset/read around a timed region."""

    def __init__(self, hw=('cycles', 'instructions', 'cache_references',
                          'cache_misses', 'branch_misses')):
        self.fds = {}
        self.hw = list(hw)
        self._fallback = False
        for name in self.hw:
            try:
                self.fds[name] = _open(PERF_TYPE_HARDWARE, HW[name])
            except OSError:
                pass
        if not self.fds:
            # cache_misses / cache_references are unsupported on many VMs;
            # fall back to software counters so the path still produces data.
            self._fallback = True
            for name in ('task_clock_ms', 'page_faults'):
                try:
                    self.fds[name] = _open(PERF_TYPE_SOFTWARE, SW[name])
                except OSError:
                    pass
        if not self.fds:
            raise OSError('no perf counters could be opened')

    @property
    def degraded(self) -> bool:
        return self._fallback

    def reset(self):
        for fd in self.fds.values():
            _libc.ioctl(ctypes.c_int(fd), ctypes.c_ulong(PERF_EVENT_IOC_RESET),
                        ctypes.c_int(0))

    def enable(self):
        for fd in self.fds.values():
            _libc.ioctl(ctypes.c_int(fd), ctypes.c_ulong(PERF_EVENT_IOC_ENABLE),
                        ctypes.c_int(0))

    def disable(self):
        for fd in self.fds.values():
            _libc.ioctl(ctypes.c_int(fd), ctypes.c_ulong(PERF_EVENT_IOC_DISABLE),
                        ctypes.c_int(0))

    def read(self) -> dict:
        out = {}
        for name, fd in self.fds.items():
            v = ctypes.c_uint64(0)
            n = _libc.read(ctypes.c_int(fd), ctypes.byref(v), ctypes.c_size_t(8))
            out[name] = int(v.value) if n == 8 else 0
        return out

    def close(self):
        for fd in self.fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds = {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def measure(fn):
    """Run fn once under counters -> (result, counter_dict)."""
    g = CounterGroup()
    try:
        g.reset(); g.enable()
        r = fn()
        g.disable()
        return r, g.read()
    finally:
        g.close()


if __name__ == '__main__':
    state, why = available()
    print(f'perf_event_open: {state.upper()} -- {why}')
    if state == 'opens_but_zero':
        # Run the workload anyway: the all-zero hardware readings ARE the
        # evidence. Software counters (task-clock, page-faults) always move,
        # so the verdict must be judged on the hardware counters only.
        g = CounterGroup()
        import time
        g.reset(); g.enable()
        t0 = time.perf_counter()
        s = sum(i * i for i in range(2_000_000))
        dt = time.perf_counter() - t0
        g.disable()
        c = g.read(); g.close()
        hw = {k: v for k, v in c.items() if k in HW}
        sw = {k: v for k, v in c.items() if k not in HW}
        print(f'workload {dt*1e3:.1f} ms -- counters after a real workload:')
        for k, v in c.items():
            print(f'  {k:18s} {v:>15,d}')
        if sw:
            print(f'  (software counters moved: {sorted(sw)} -- expected, and')
            print('   irrelevant: they say nothing about the PMU)')
        if hw and not any(hw.values()):
            print(f'  hardware counters {sorted(hw)} all read zero across')
            print(f'  {dt*1e3:.0f} ms of work')
            print('  -> the events were accepted but never counted. That is')
            print('     PMU passthrough missing at the hypervisor, not an OS')
            print('     permission problem; no kernel setting can fix it.')
            print('  -> Path B labels cannot be collected on this machine.')
        elif not hw:
            print('  no hardware counters were opened at all -- the group')
            print('  degraded to software counters, so this run says nothing')
            print('  about the PMU. Re-run on the target machine.')
        else:
            print(f'  hardware counters DID increment: '
                  f'{[k for k, v in hw.items() if v]}')
            print('  -> the preflight disagrees with itself; report this.')
    if state in ('full', 'software_only'):
        g = CounterGroup()
        print('counters opened:', list(g.fds))
        if g.degraded:
            print('  (degraded: fell back to software counters)')
        import time
        g.reset(); g.enable()
        t0 = time.perf_counter()
        s = sum(i * i for i in range(2_000_000))
        dt = time.perf_counter() - t0
        g.disable()
        c = g.read(); g.close()
        print(f'workload {dt*1e3:.1f} ms')
        for k, v in c.items():
            print(f'  {k:18s} {v:>15,d}')
        if 'cycles' in c and c['cycles']:
            print(f'  IPC {c.get("instructions",0)/c["cycles"]:.3f}')
