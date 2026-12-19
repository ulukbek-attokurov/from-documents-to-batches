"""Machine facts recorded next to timings: the CPU frequency policy changes results on laptops."""

from __future__ import annotations

from pathlib import Path

CPUFREQ = Path("/sys/devices/system/cpu/cpu0/cpufreq")
PLATFORM_PROFILE = Path("/sys/firmware/acpi/platform_profile")


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def power_policy(
    cpufreq: Path = CPUFREQ, profile: Path = PLATFORM_PROFILE
) -> dict[str, str | None]:
    """Return the CPU frequency policy of cpu0; None where a file is absent (common in VMs).

    A power-saving profile can hold a steady thread at a low clock and distort a timing comparison,
    so every timing result stores this policy.
    """
    return {
        "cpufreq_driver": _read(cpufreq / "scaling_driver"),
        "governor": _read(cpufreq / "scaling_governor"),
        "epp": _read(cpufreq / "energy_performance_preference"),
        "platform_profile": _read(profile),
    }
