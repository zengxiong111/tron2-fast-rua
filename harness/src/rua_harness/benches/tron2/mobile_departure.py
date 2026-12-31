"""Measured low-speed departure from the known clear Changchun simulation bay.

The caller owns task sequencing and must first verify the handoff. No hardware
command, scripted object motion, or implicit scene reset is used here.
"""

import math

from ...kernel.host import CallFailed
from .chassis_feedback import audit, displacement, planar, steering


def _clear(hand):
    if hand["contacts"] != 0 or not 0.9 <= hand["opening"] <= 1.0:
        raise ValueError("left fingers are not open and clear")


def _aligned(status):
    return max(status["steering_error_deg"]) <= 10 and not any(status["steering_saturated"])


def _roll_angle(mobile):
    # Wheels can reverse, so average their rolling axes modulo pi. Near a
    # transverse heading, intermediate rolling reduces the steering jump.
    angles = mobile["steering_rad"]
    axis = math.atan2(sum(math.sin(2 * a) for a in angles), sum(math.cos(2 * a) for a in angles)) / 2
    if abs(axis) < math.radians(12):
        axis = max((math.remainder(a, math.pi) for a in angles), key=abs)
    return max(-0.55, min(0.55, axis * 0.5))


def depart(robot, *, settle=None):
    """Return retreat_ok, reason and exit_moves-compatible segments, including the lift.

    Success requires measured displacement in the initial chassis frame and
    stopped wheels. The last pose is checked after each drive's braking period.
    The corridor is a simulation acceptance criterion, not obstacle detection.
    """
    segments = []
    report = dict(retreat_ok=False, reason="", reverse_m=0.0, left_m=0.0, yaw_rad=0.0, segments=segments)

    def command(vx, vy, n):
        args = dict(vx=vx, vy=vy, wz=0.0, lift=0.0, n=n)
        segment = dict(call=dict(tool="drive", args=args))
        segments.append(segment)
        end = robot.drive(**args)
        segment["result"] = end
        status = steering(end)
        segment["steering"] = status
        if not status["stopped"] and settle is not None:
            # Hold zero command while observing the delayed brake response.
            segment["before_settle"] = end
            end = settle()
            segment["result"] = end
            status = steering(end)
            segment["steering"] = status
        if not status["stopped"]:
            raise ValueError("wheel brake failed")
        if not abs(end["lift_m"]) <= 0.008:
            raise ValueError("lift did not clear the work surface")
        _clear(robot.state().left)
        return end, status

    try:
        state = robot.state()
        _clear(state.left)
        if not steering(state.mobile)["stopped"]:
            raise ValueError("base already moving")
        planar(state.mobile)
        start, status = command(0.0, 0.0, 28)
        planar(start)
        end = start
        align_count = 0
        for _ in range(6):
            previous = report["reverse_m"]
            # Keep the last part of the retreat straight. Allow at most two
            # diagonal pulses, each followed by a short longitudinal probe.
            if not _aligned(status):
                if align_count >= 4:
                    raise ValueError("steering did not converge")
                angle = _roll_angle(end) if align_count % 2 == 0 else 0.0
                if abs(report["left_m"]) > 0.016 or previous > 0.12:
                    angle = 0.0
                # Bound lateral demand to ~8 mm per pulse.
                speed = 0.12
                n = min(3, max(1, round((0.17 - previous) / (speed * 0.04))))
                if align_count and previous < 0.08 and max(status["steering_error_deg"]) > 45:
                    # A loaded front caster may stick after the transverse
                    # probe. Allow the wheels to roll while steering straight.
                    angle, speed, n = 0.0, 0.16, 10
                align_count += 1
                end, status = command(-speed * math.cos(angle), -speed * math.sin(angle), n)
            else:
                n = min(48, max(1, round((0.17 - previous) / (0.09 * 0.04))))
                end, status = command(-0.09, 0.0, n)
            delta = displacement(start, end)
            segments[-1]["retreat"] = delta
            report.update(delta)
            reverse = delta["reverse_m"]
            # Allow at most 15 mm of front overhang travel while modules
            # pivot at the known clear simulated station. Hold final limits.
            minimum = -0.015 if align_count and previous <= 0 else -0.005
            if not minimum <= reverse <= 0.20 or abs(delta["left_m"]) > 0.03 or abs(delta["yaw_rad"]) > 0.10:
                raise ValueError("departure outside simulation corridor")
            if reverse >= 0.15:
                report.update(audit({"exit_moves": segments}))
                if not report["retreat_ok"]:
                    raise ValueError("distance achieved but steering not settled")
                report["reason"] = "measured retreat complete"
                return report
            if _aligned(status) and n > 3 and reverse - previous < 0.002:
                raise ValueError("reverse motion stalled")
        raise ValueError("departure motion budget exhausted")
    except (CallFailed, ValueError, RuntimeError, OSError) as error:
        report["reason"] = str(error)
        return report
