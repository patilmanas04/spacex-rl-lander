import gymnasium as gym
from gymnasium import spaces
import numpy as np

class SpaceXBoosterEnv(gym.Env):
    """2D SpaceX-style booster landing env with drag, wind, and continuous throttle/gimbal."""
    metadata = {
        "render_modes": ["human"],
        "render_fps": 60
    }

    def __init__(self, render_mode = None, wind_scale=1.5):
        super().__init__()
        self.render_mode = render_mode
        self.wind_scale = wind_scale
        self.dt = 1.0 / 60.0

        # World coordinates: pad is at (0.0, 0.0), ground is y = 0.0
        self.world_half_w = 120.0
        self.world_top = 140.0
        self.pad_half_w = 14.0

        # Physics constants (scaled units)
        self.gravity = 9.81
        self.max_thrust_acc = 22.0
        self.max_ang_acc = 4.5
        self.drag_coeff = 0.0025
        self.fuel_burn_rate = 0.12

        high = np.ones(9, dtype=np.float32) * 5.0
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.screen = None
        self.clock = None
        self.state = None
        self.prev_shaping = None
        self.steps = 0
        self.max_steps = 1200

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        x = self.np_random.uniform(-75.0, 75.0)
        y = self.np_random.uniform(75.0, 125.0)
        vx = self.np_random.uniform(-18.0, 18.0)
        vy = self.np_random.uniform(-22.0, -5.0)
        theta = self.np_random.uniform(-0.45, 0.45)
        omega = self.np_random.uniform(-0.6, 0.6)
        fuel = 1.0
        wind = self.np_random.uniform(-1.0, 1.0) * self.wind_scale
        self.base_wind = wind  # gusts fluctuate around this per-episode value

        self.state = np.array([x, y, vx, vy, theta, omega, fuel, wind], dtype=np.float32)
        self.steps = 0
        self.prev_shaping = self._compute_shaping(self.state)
        return self._get_obs(), {}

    def _get_obs(self):
        x, y, vx, vy, theta, omega, fuel, wind = self.state
        return np.array([
            x / self.world_half_w,
            y / self.world_top,
            vx / 40.0,
            vy / 40.0,
            np.sin(theta),
            np.cos(theta),
            omega / 5.0,
            fuel,
            wind / 10.0,
        ], dtype=np.float32)

    def _compute_shaping(self, s):
        x, y, vx, vy, theta, omega, fuel, _ = s
        dist_norm = np.hypot(x / 30.0, y / 50.0)
        target_vy = -np.clip(0.25 * y + 1.5, 1.5, 25.0)
        # Ideal sideways speed: head toward the pad, slowing as you get close.
        # The speed limit shrinks from 8 (high up) to 1.5 (at the ground) so it arrives slowly.
        max_vx = 1.5 + 6.5 * np.clip(y / 40.0, 0.0, 1.0)
        target_vx = -np.clip(0.2 * x, -max_vx, max_vx)
        speed_err = abs(vy - target_vy) / 20.0 + abs(vx - target_vx) / 20.0
        # Tilt is needed to steer when high up; it only matters fully near the ground
        near_ground = np.clip(1.0 - y / 40.0, 0.0, 1.0)
        angle_err = (0.25 + 0.75 * near_ground) * abs(theta) + 0.25 * abs(omega)
        return -100.0 * dist_norm - 30.0 * speed_err - 40.0 * angle_err + 10.0 * fuel

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        raw_throttle, gimbal = float(action[0]), float(action[1])

        x, y, vx, vy, theta, omega, fuel, wind = self.state
        self.steps += 1

        throttle = 0.5 * (raw_throttle + 1.0)
        if fuel <= 0.0:
            throttle = 0.0
            fuel = 0.0
        else:
            fuel = max(0.0, fuel - self.fuel_burn_rate * throttle * self.dt)

        # Smooth gusts (Ornstein-Uhlenbeck): pulled back toward base_wind, noise scaled by sqrt(dt)
        wind = float(
            wind
            + 0.5 * (self.base_wind - wind) * self.dt
            + 0.5 * self.wind_scale * np.sqrt(self.dt) * self.np_random.normal()
        )

        thrust_acc = throttle * self.max_thrust_acc
        ax_thrust = -thrust_acc * np.sin(theta)
        ay_thrust = thrust_acc * np.cos(theta)

        speed = np.hypot(vx, vy) + 1e-8
        ax_drag = -self.drag_coeff * speed * vx
        ay_drag = -self.drag_coeff * speed * vy

        ax = ax_thrust + ax_drag + wind
        ay = ay_thrust + ay_drag - self.gravity

        gimbal_authority = 0.35 + 0.65 * throttle
        alpha = gimbal * self.max_ang_acc * gimbal_authority - 0.35 * omega

        vx = vx + ax * self.dt
        vy = vy + ay * self.dt
        x = x + vx * self.dt
        y = y + vy * self.dt
        omega = omega + alpha * self.dt
        theta = float(np.arctan2(
            np.sin(theta + omega * self.dt),
            np.cos(theta + omega * self.dt),
        ))

        self.state = np.array([x, y, vx, vy, theta, omega, fuel, wind], dtype=np.float32)

        shaping = self._compute_shaping(self.state)
        reward = (shaping - self.prev_shaping) - 0.05 * (throttle ** 2) - 0.02 * (gimbal ** 2)
        self.prev_shaping = shaping

        terminated = False
        truncated = False

        out_of_bounds = abs(x) > self.world_half_w or y > self.world_top * 1.3
        if out_of_bounds:
            reward -= 120.0
            terminated = True
        elif y <= 0.0:
            y = 0.0
            self.state[1] = 0.0
            on_pad = abs(x) <= self.pad_half_w
            upright = abs(theta) < 0.14
            soft_landing = abs(vx) < 3.0 and abs(vy) < 4.5 and abs(omega) < 0.4

            if on_pad and upright and soft_landing:
                reward += 250.0 + 50.0 * fuel
            else:
                reward -= 150.0
            terminated = True
        elif self.steps >= self.max_steps:
            reward -= 150.0
            truncated = True

        if self.render_mode == "human":
            self.render(throttle, gimbal)

        return self._get_obs(), float(reward), terminated, truncated, {}

    def render(self, throttle=0.0, gimbal=0.0):
        import pygame
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((900, 650))
            pygame.display.set_caption("SpaceX Booster Physics Check")
            self.clock = pygame.time.Clock()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return

        w, h = self.screen.get_size()
        scale = 3.6
        pad_px_x = int(w / 2)
        ground_px_y = int(h - 70)

        def to_px(wx, wy):
            return int(pad_px_x + wx * scale), int(ground_px_y - wy * scale)

        self.screen.fill((10, 14, 24))

        pygame.draw.line(self.screen, (60, 70, 90), (0, ground_px_y), (w, ground_px_y), 3)
        pad_left = int(pad_px_x - self.pad_half_w * scale)
        pad_right = int(pad_px_x + self.pad_half_w * scale)
        pygame.draw.rect(
            self.screen, (235, 180, 40),
            (pad_left, ground_px_y - 6, pad_right - pad_left, 8),
        )

        x, y, vx, vy, theta, omega, fuel, wind = self.state
        rx, ry = to_px(x, y)

        rocket_h = int(28 * scale * 0.35)
        rocket_w = int(6 * scale * 0.35)
        surf = pygame.Surface((60, 120), pygame.SRCALPHA)
        cx, cy = 30, 60
        pygame.draw.rect(
            surf, (235, 240, 248),
            (cx - rocket_w // 2, cy - rocket_h // 2, rocket_w, rocket_h),
            border_radius=3,
        )
        pygame.draw.rect(
            surf, (45, 52, 66),
            (cx - rocket_w // 2, cy - rocket_h // 2, rocket_w, 8),
        )

        if throttle > 0.02:
            flame_len = int(throttle * 28)
            # Local (unrotated) frame: flame points straight down, offset only by gimbal.
            # Positive gimbal spins the nose left (CCW), so the exhaust deflects left.
            nozzle_angle = gimbal * 0.25
            fx = int(cx - np.sin(nozzle_angle) * flame_len)
            fy = int(cy + rocket_h // 2 + np.cos(nozzle_angle) * flame_len)
            pygame.draw.line(
                surf, (255, 130, 30),
                (cx, cy + rocket_h // 2), (fx, fy),
                max(3, int(throttle * 8)),
            )

        rot_surf = pygame.transform.rotate(surf, np.degrees(theta))
        rect = rot_surf.get_rect(center=(rx, ry))
        self.screen.blit(rot_surf, rect.topleft)

        pygame.display.flip()
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.screen is not None:
            import pygame
            pygame.quit()
            self.screen = None