"""Post-PD X2 torque response; equations and provenance in docs/torque_response.md."""

import json
import math

import torch


def waist_jacobian(q, geometry):
    """d(motor angle)/d(pitch, roll), on the installed HAL crank branch."""
    p, r = q[:, :1], q[:, 1:2]
    g = geometry
    side = torch.cat((-torch.ones_like(p), torch.ones_like(p)), -1)
    x, y, z = (g["ballJoint_pos_" + axis] for axis in ("x", "y", "z"))
    distance = x * (1 - p.cos()) - z * p.sin()
    height = z * p.cos() - x * p.sin()
    cy = r.cos() * side * y - r.sin() * height
    cz = r.sin() * side * y + r.cos() * height
    dy, dz = cy - side * g["motorCenter_pos_y"], cz - g["motorCenter_pos_z"]
    length = (dy.square() + dz.square()).sqrt()
    along = (g["motor_crank"] ** 2 - g["linkage_length"] ** 2 + distance.square() + length.square()) / (2 * length)
    cross = (g["motor_crank"] ** 2 - along.square()).sqrt()
    branch = torch.where(-side * dz > 0, -1., 1.)
    vy = (along * dy - branch * cross * dz) / length
    vz = (along * dz + branch * cross * dy) / length
    ey, ez = vy - dy, vz - dz
    denominator = -ey * vz + ez * vy
    hp = -z * p.sin() - x * p.cos()
    dp = x * p.sin() - z * p.cos()
    pitch = (ey * (-r.sin() * hp) + ez * r.cos() * hp - distance * dp) / denominator
    roll = (-ey * cz + ez * cy) / denominator
    return torch.stack((pitch, roll), -1)


def motor_torque(torque, jacobian):
    """Solve J.T @ motor = joint for a batch of 2-by-2 transmissions."""
    a, b = jacobian[:, 0, 0], jacobian[:, 0, 1]
    c, d = jacobian[:, 1, 0], jacobian[:, 1, 1]
    p, r = torque.unbind(-1)
    return torch.stack((d * p - c * r, a * r - b * p), -1) / (a * d - b * c).unsqueeze(-1)


class TorqueResponse:
    def __init__(self, names, control, path, num_envs, device, dt):
        config = json.loads(path.read_text())
        self.geometry = config["waist"]
        self.waist = torch.tensor([names.index("waist_" + axis + "_joint")
                                   for axis in ("pitch", "roll")], device=device)
        rows = []
        for name in names:
            if name.startswith("head_"):
                rows.append([0., 0., 1., 0.])
            else:
                key = {"waist_pitch_joint": "waist_motor_1", "waist_roll_joint": "waist_motor_2"}.get(name, name)
                row = config["drives"][key]
                rows.append([row[k] for k in ("delay_ms", "filter_ms", "direct_gain", "filtered_gain")])
        params = torch.tensor(rows, device=device)
        self.direct, self.gain = params[:, 2], params[:, 3]
        self.dt = dt
        self.kp = torch.tensor([control[n]["kp"] for n in names], device=device)
        self.kd = torch.tensor([control[n]["kd"] for n in names], device=device)
        self.kp_scale = torch.ones(num_envs, len(names), device=device)
        self.kd_scale = torch.ones_like(self.kp_scale)
        delay_steps = params[:, 0] * .001 / dt
        self.steps = delay_steps.floor().long()
        self.fraction = (delay_steps - self.steps) * dt
        self.tau = torch.where(params[:, 1] > 0, params[:, 1] * .001, 1.)
        self.length = math.ceil(max(row[0] for row in rows) * .001 / dt) + 2
        self.history = torch.zeros(num_envs, len(names), self.length, device=device)
        self.filtered = torch.zeros(num_envs, len(names), device=device)
        self.cursor = torch.zeros((), dtype=torch.long, device=device)

    def pd(self, target, q, qd, env_ids=slice(None)):
        return (self.kp * self.kp_scale[env_ids] * (target - q)
                - self.kd * self.kd_scale[env_ids] * qd)

    def reset(self, q, qd, env_ids):
        """Start the new episode at the steady response of its initial PD command."""
        torque = self.pd(q, q, qd, env_ids)
        torque[:, self.waist] = motor_torque(torque[:, self.waist], waist_jacobian(q[:, self.waist], self.geometry))
        self.history[env_ids] = torque.unsqueeze(-1)
        self.filtered[env_ids] = torque

    def reset_masked(self, q, qd, mask):
        torque = self.pd(q, q, qd)
        torque[:, self.waist] = motor_torque(torque[:, self.waist], waist_jacobian(q[:, self.waist], self.geometry))
        self.history.copy_(torch.where(mask[:, None, None], torque.unsqueeze(-1), self.history))
        self.filtered.copy_(torch.where(mask[:, None], torque, self.filtered))

    def _integrate(self, u, duration):
        """Exact filter state and torque integral for one constant-input interval."""
        decay = -torch.expm1(-duration / self.tau)
        integral = u * duration + (self.filtered - u) * self.tau * decay
        self.filtered.add_((u - self.filtered) * decay)
        return self.direct * u * duration + self.gain * integral

    def step(self, target, q, qd):
        torque = self.pd(target, q, qd)
        jacobian = waist_jacobian(q[:, self.waist], self.geometry)
        torque[:, self.waist] = motor_torque(torque[:, self.waist], jacobian)
        self.history.index_copy_(2, self.cursor.reshape(1), torque.unsqueeze(-1))
        recent = (self.cursor - self.steps) % self.length
        older = (recent - 1) % self.length
        def read(index):
            return self.history.gather(2, index[None, :, None].expand(torque.shape[0], -1, 1)).squeeze(-1)
        # ZOH input switches at the fractional delay inside this physics step.
        output = (self._integrate(read(older), self.fraction)
                  + self._integrate(read(recent), self.dt - self.fraction)) / self.dt
        output[:, self.waist] = (jacobian.transpose(1, 2) @ output[:, self.waist, None]).squeeze(-1)
        self.cursor.add_(1).remainder_(self.length)
        return output
