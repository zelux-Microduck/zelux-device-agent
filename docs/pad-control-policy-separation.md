# Web control, velocity parking, and policy lifecycle

These are independent operations. None is an emergency torque-off command.

| Operation | Page ownership | Velocity intent | Robotd policy |
| --- | --- | --- | --- |
| `pad.op {op:"control", on:true}` | Acquire a new generation | Clear previous intent and request zero | Unchanged |
| `pad.stop {lease_generation}` | Retained | Request zero | Unchanged |
| `pad.op {op:"policy", on:true, lease_generation}` | Retained | Clear input before enabling | Explicitly enable, verify readiness |
| `pad.op {op:"policy", on:false, lease_generation}` | Retained | Request zero | Explicitly disable and verify |
| `pad.op {op:"control", on:false, lease_generation}` | Release | Clear intent and request zero | Unchanged |
| Input heartbeat expiry | Retained | Clear stale intent and request zero | Unchanged |
| Page hidden, unmounted, or WebSocket disconnected | Release | Clear intent and request zero | Unchanged |

Session identity is supplied by the server, not trusted from the browser. Only
the current owner with the matching generation may operate policy or velocity.
Another page must explicitly request `force:true` to take over. A stale page's
ownership release is a read-only success, not permission to stop its successor.

Ownership acquisition does not initialize, enable policy, or enable joystick
input. The UI provides Stand up (also virtual Start / robot.init), Start walking,
and Stop walking. Stopping does not re-home or torque off, and cannot guarantee
physical posture retention when feedback is faulty. There are no separate driving enter/exit buttons. Start
walking acquires page control when needed, then explicitly enables policy; Stop
acquires control when needed, then explicitly disables policy. Neither operation
silently forces takeover from another page. Merely opening the page does not
acquire control or enable policy. Departure releases page control automatically.
Stop policy retains the page lease so Start walking can reuse it. Initialization
automatically releases an idle page lease first; a running policy must stop before
initialization. It never enables policy as a side effect.

Releasing page ownership leaves the persistent Agent-to-robotd driver connection
open. Robotd's connection-bound driver lease is separate from the page lease.
This is required to avoid turning page release into implicit policy shutdown.
Agent shutdown or an actual driver socket failure still invokes robotd's EOF
safety behavior; there is no automatic driver reacquisition or policy re-enable.

A speed send failure clears queued velocity, not page ownership. A timeout may
recover using fresh input on the same socket; a disconnected or refused driver
requires explicit policy enable. Zero-velocity requests are not proof of physical
standstill; real policy state comes from fresh robotd telemetry, not page ownership.

The legacy `drive` and `start` commands remain combined compatibility operations.
`drive on` acquires ownership and enables policy; `drive off` closes policy and
releases ownership. The new Studio lifecycle uses `control`, `stop`, and `policy`
instead. Deploy Agent and Studio together; no robotd protocol change is required.

## Loaded model actions

On hardware, action keys and `pad.skill` go through `HAL.robot_skill` and the existing
RobotdMotion driver socket to `robot.do`. They never substitute train-module state updates
or a direct servo-pose fallback for a controller acknowledgement. A page must hold the current
lease and the policy must already be ready; a skill does not initialize, enable or take over.
The sitstand action requests `sit_toggle`, leaving the actual seat/rise state to robotd.
An unavailable model is a refusal, not a broken transport, and does not discard the walking
driver socket. A held roulade refreshes at 100 ms only while the original key, lease and
virtual heartbeat remain valid; release, policy stop, inhibition and disconnect end refresh.

## Stop confirmation with an execution fault

Policy-off confirmation accepts an explicit `execution.policy_enabled: false`
even when an execution fault remains. The response retains `execution.fault`
and exposes a `warning` shown by Studio and the Agent pad note. This also applies
when the driver socket has already closed and robotd confirms policy off.
Policy-on, missing status, or an unreadable response never counts as confirmed off.
Policy-on confirmation still rejects execution faults and requires fresh, ready
IMU/control feedback. Stopping does not clear faults or automatically re-enable.
