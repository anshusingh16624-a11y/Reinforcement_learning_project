import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.utils.seeding import np_random

import pymunk
from pymunk import Vec2d


@dataclass(frozen=True)
class TerrainParams:
    track_length: float = 220.0
    start_x: float = 10.0
    base_y: float = 7.0
    amp1: float = 2.5
    freq1: float = 70.0
    amp2: float = 1.8
    freq2: float = 28.0
    noise_amp: float = 1.4
    noise_scale: float = 22.0


class CarEnv(gym.Env):
    """
    2D hill-climb environment.

    Observation:
      [angle, vel_x, vel_y, angular_velocity, lidar_0...lidar_{N-1}]

    Action (discrete):
      0 = brake, 1 = coast, 2 = accelerate
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        *,
        render_mode: Optional[str] = None,
        seed: Optional[int] = None,
        max_steps: int = 900,
        dt: float = 1.0 / 60.0,
        frame_skip: int = 3,
        lidar_rays: int = 7,
        lidar_fan_degrees: float = 50.0,
        max_lidar_range: float = 22.0,
        terrain: TerrainParams = TerrainParams(),
        engine_force: float = 110.0,
        brake_force: float = 150.0,
        crash_angle_radians: float = math.radians(75),
        out_of_bounds_y: float = -25.0,
        goal_x: Optional[float] = None,
        pixels_per_meter: int = 40,
        screen_width: int = 1000,
        screen_height: int = 600,
    ):
        super().__init__()

        if render_mode not in (None, "human", "rgb_array"):
            raise ValueError("render_mode must be None, 'human', or 'rgb_array'")

        self.render_mode = render_mode
        self._np_random = np_random(seed)[0]

        self.dt = float(dt)
        self.frame_skip = int(frame_skip)
        self.max_steps = int(max_steps)

        self.lidar_rays = int(lidar_rays)
        self.lidar_fan_degrees = float(lidar_fan_degrees)
        self.max_lidar_range = float(max_lidar_range)

        self.terrain_params = terrain
        self.track_length = float(terrain.track_length)
        self.start_x = float(terrain.start_x)
        self.base_y = float(terrain.base_y)
        self.goal_x = float(goal_x) if goal_x is not None else self.track_length - 10.0

        # Controls (discrete)
        self.engine_force = float(engine_force)
        self.brake_force = float(brake_force)

        # Termination conditions
        self.crash_angle_radians = float(crash_angle_radians)
        self.out_of_bounds_y = float(out_of_bounds_y)

        # Rendering
        self.pixels_per_meter = int(pixels_per_meter)
        self.screen_width = int(screen_width)
        self.screen_height = int(screen_height)

        # Spaces
        self.action_space = spaces.Discrete(3)
        obs_dim = 4 + self.lidar_rays
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        # Pymunk simulation state
        self.space: Optional[pymunk.Space] = None
        self.chassis_body: Optional[pymunk.Body] = None
        self.wheel_bodies: Tuple[pymunk.Body, ...] = ()
        self.terrain_points: Tuple[Tuple[float, float], ...] = ()

        # Episode bookkeeping
        self._step_count = 0
        self._prev_x = 0.0

        # Rendering handles
        self._pygame = None
        self._screen = None
        self._clock = None
        self._render_initialized = False

    def _terrain_function(self, x: float) -> float:
        p = self.terrain_params
        # Smooth "rolling hills" component (your blueprint-style formula).
        y = p.base_y
        y += p.amp1 * math.sin(x / p.freq1)
        y += p.amp2 * math.sin(x / p.freq2)
        return y

    def _generate_terrain_profile(self) -> Tuple[Tuple[float, float], ...]:
        p = self.terrain_params

        # Smooth noise sampled at a coarse grid and linearly interpolated.
        dx = 2.5
        xs = np.arange(0.0, p.track_length + dx, dx, dtype=np.float32)

        # Coarse anchor points for noise.
        noise_step = max(8.0, p.noise_scale)
        noise_xs = np.arange(0.0, p.track_length + noise_step, noise_step, dtype=np.float32)
        noise_vals = self._np_random.uniform(-1.0, 1.0, size=len(noise_xs)).astype(np.float32)
        noise_vals = noise_vals * p.noise_amp

        def noise_at(xx: float) -> float:
            # Linear interpolation over noise anchors.
            if xx <= float(noise_xs[0]):
                return float(noise_vals[0])
            if xx >= float(noise_xs[-1]):
                return float(noise_vals[-1])
            j = int((xx - float(noise_xs[0])) / noise_step)
            x0 = float(noise_xs[j])
            t = (xx - x0) / float(noise_step)
            return float((1.0 - t) * noise_vals[j] + t * noise_vals[j + 1])

        points = []
        for x in xs:
            y = self._terrain_function(float(x)) + noise_at(float(x))
            points.append((float(x), float(y)))

        # Make the start region mostly flat to avoid immediate instability.
        start_flat_len = 18.0
        start_y = self._terrain_function(self.start_x)
        for i, (x, _) in enumerate(points):
            if self.start_x <= x <= self.start_x + start_flat_len:
                _, old = points[i]
                # Blend toward flat start height.
                t = (x - self.start_x) / start_flat_len
                points[i] = (x, (1.0 - t) * old + t * start_y)

        return tuple(points)

    def _terrain_y_at(self, x: float) -> float:
        pts = self.terrain_points
        if not pts:
            return self.base_y

        if x <= pts[0][0]:
            return float(pts[0][1])
        if x >= pts[-1][0]:
            return float(pts[-1][1])

        # Find segment via linear scan with step size ~2.5m. Track lengths are small.
        # This is acceptable for lidar sampling; we only cast a handful of rays.
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            if x0 <= x <= x1:
                if x1 == x0:
                    return float(y0)
                t = (x - x0) / (x1 - x0)
                return float((1.0 - t) * y0 + t * y1)
        return float(pts[-1][1])

    def _get_lidar_distances(self) -> np.ndarray:
        """
        Lidar approximated by stepping along rays and finding first intersection with
        the (single-valued) terrain profile y(x).
        """
        assert self.chassis_body is not None

        angle = float(self.chassis_body.angle)
        pos = self.chassis_body.position

        forward = Vec2d(math.cos(angle), math.sin(angle))
        # Cast from slightly ahead of the chassis center.
        origin = Vec2d(pos.x, pos.y) + forward * 1.2
        origin = Vec2d(origin.x, origin.y)

        half_fan = math.radians(self.lidar_fan_degrees) / 2.0
        ray_angles = np.linspace(-half_fan, half_fan, self.lidar_rays, dtype=np.float32)

        # Sample resolution for ray intersection.
        step = 0.08
        max_steps = int(self.max_lidar_range / step)

        out = np.zeros((self.lidar_rays,), dtype=np.float32)
        for i, rel in enumerate(ray_angles):
            ray_dir = Vec2d(math.cos(angle + float(rel)), math.sin(angle + float(rel)))
            # If ray points backward, it cannot help forward navigation.
            if ray_dir.dot(forward) <= 0.0:
                out[i] = 0.0
                continue

            hit_t = None
            for k in range(1, max_steps + 1):
                t = k * step
                p = origin + ray_dir * t
                terrain_y = self._terrain_y_at(float(p.x))
                # Terrain is "hit" when the ray point is at or below surface.
                if p.y <= terrain_y:
                    hit_t = t
                    break
            out[i] = float(self.max_lidar_range if hit_t is None else hit_t)
        return out

    def _build_world(self) -> None:
        assert self.space is not None

        # Terrain
        self.terrain_points = self._generate_terrain_profile()

        # Static ground segments
        ground_body = self.space.static_body
        pts = self.terrain_points
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            seg = pymunk.Segment(ground_body, (x0, y0), (x1, y1), 0.0)
            seg.friction = 1.1
            seg.elasticity = 0.05
            self.space.add(seg)

        # Car (chassis + 2 wheels connected with damped springs)
        # Units are meters.
        chassis_w = 1.1
        chassis_h = 0.38
        wheel_radius = 0.33
        wheel_separation = chassis_w * 0.45

        ground_y = self._terrain_y_at(self.start_x)
        # Suspension rest length: distance from chassis bottom anchor to wheel center at equilibrium.
        suspension_rest = 0.62

        chassis_mass = 8.0
        wheel_mass = 2.2

        # Moment of inertia (approx for box/circle).
        chassis_moment = pymunk.moment_for_box(chassis_mass, (chassis_w, chassis_h))
        wheel_moment = pymunk.moment_for_circle(wheel_mass, 0.0, wheel_radius)

        chassis_body = pymunk.Body(chassis_mass, chassis_moment)
        chassis_body.position = (self.start_x, ground_y + wheel_radius + suspension_rest + chassis_h / 2.0)
        chassis_body.angle = 0.0
        chassis_body.angular_velocity = 0.0

        chassis_shape = pymunk.Poly.create_box(chassis_body, (chassis_w, chassis_h))
        chassis_shape.friction = 0.9
        chassis_shape.elasticity = 0.1
        chassis_shape.density = 1.0
        self.space.add(chassis_body, chassis_shape)

        # Wheels
        # Place wheel centers under chassis (left/right).
        y_wheel = chassis_body.position.y - suspension_rest - chassis_h / 2.0
        left_wheel = pymunk.Body(wheel_mass, wheel_moment)
        right_wheel = pymunk.Body(wheel_mass, wheel_moment)
        left_wheel.position = (chassis_body.position.x - wheel_separation, y_wheel)
        right_wheel.position = (chassis_body.position.x + wheel_separation, y_wheel)

        left_shape = pymunk.Circle(left_wheel, wheel_radius)
        right_shape = pymunk.Circle(right_wheel, wheel_radius)
        for sh in (left_shape, right_shape):
            sh.friction = 1.4
            sh.elasticity = 0.05
        self.space.add(left_wheel, right_wheel, left_shape, right_shape)

        # Springs: connect wheel centers to chassis anchors.
        # This keeps "suspension-like" bounce over terrain bumps.
        k = 550.0  # spring stiffness
        c = 18.0  # damping

        anchor_y = -chassis_h / 2.0
        chassis_anchor_left = (-wheel_separation, anchor_y)
        chassis_anchor_right = (wheel_separation, anchor_y)

        spring_left = pymunk.DampedSpring(
            chassis_body,
            left_wheel,
            chassis_anchor_left,
            (0.0, 0.0),
            suspension_rest,
            k,
            c,
        )
        spring_right = pymunk.DampedSpring(
            chassis_body,
            right_wheel,
            chassis_anchor_right,
            (0.0, 0.0),
            suspension_rest,
            k,
            c,
        )
        self.space.add(spring_left, spring_right)

        # Reduce angular "snapping" a bit.
        chassis_body.angular_damping = 0.25
        left_wheel.angular_damping = 0.35
        right_wheel.angular_damping = 0.35

        self.chassis_body = chassis_body
        self.wheel_bodies = (left_wheel, right_wheel)

        # Mild global damping for numerical stability.
        self.space.damping = 0.999

    def _reset_pymunk(self) -> None:
        self.space = pymunk.Space()
        self.space.gravity = (0.0, -9.81)

        # Pymunk step: stable for small dt.
        self.space.iterations = 10

        self._build_world()

    def _apply_action(self, action: int) -> None:
        assert self.chassis_body is not None

        # Force along the chassis forward axis.
        angle = float(self.chassis_body.angle)
        forward = Vec2d(math.cos(angle), math.sin(angle))
        fwd_force = forward * self.engine_force

        if action == 0:
            # Brake: apply opposite direction relative to forward axis.
            force = -forward * self.brake_force
        elif action == 2:
            force = fwd_force
        else:
            force = Vec2d(0.0, 0.0)

        # Apply to chassis center (lets terrain contacts + suspension create rotation).
        self.chassis_body.apply_force_at_world_point(force, self.chassis_body.position)

        # Extra stabilizing damping based on pitch angle (small, not "cheating" control).
        self.chassis_body.angular_velocity *= 0.995

    def _get_obs(self) -> np.ndarray:
        assert self.chassis_body is not None

        angle = float(self.chassis_body.angle)
        vel = self.chassis_body.velocity
        ang_vel = float(self.chassis_body.angular_velocity)
        lidar = self._get_lidar_distances()

        obs = np.array([angle, float(vel.x), float(vel.y), ang_vel], dtype=np.float32)
        obs = np.concatenate([obs, lidar.astype(np.float32)], axis=0)
        return obs

    def _is_crash(self) -> bool:
        assert self.chassis_body is not None
        if abs(float(self.chassis_body.angle)) > self.crash_angle_radians:
            return True
        if float(self.chassis_body.position.y) < self.out_of_bounds_y:
            return True
        return False

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._np_random = np_random(seed)[0]

        self._step_count = 0
        self._reset_pymunk()
        assert self.chassis_body is not None

        self._prev_x = float(self.chassis_body.position.x)
        obs = self._get_obs()

        if self.render_mode is not None:
            self._ensure_pygame()
            self._draw()

        return obs, {}

    def step(self, action: int):
        assert self.space is not None
        self._step_count += 1

        # Gymnasium allows numpy scalar actions; normalize to int.
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        self._apply_action(action)

        # Step physics.
        for _ in range(self.frame_skip):
            self.space.step(self.dt)

        assert self.chassis_body is not None
        cur_x = float(self.chassis_body.position.x)
        forward_progress = cur_x - self._prev_x

        angle = float(self.chassis_body.angle)
        angle_penalty = 0.08 * abs(angle)

        crashed = self._is_crash()
        terminated = False
        truncated = False

        reward = forward_progress - angle_penalty

        # Success
        if cur_x >= self.goal_x:
            terminated = True
            reward += 50.0

        # Crash/fall
        if crashed:
            terminated = True
            reward -= 100.0

        if self._step_count >= self.max_steps:
            truncated = True

        self._prev_x = cur_x

        obs = self._get_obs()
        info = {
            "step_count": self._step_count,
            "x": cur_x,
            "angle": angle,
            "crashed": crashed,
        }

        if self.render_mode is not None:
            self._draw()

        return obs, float(reward), bool(terminated), bool(truncated), info

    def _ensure_pygame(self) -> None:
        if self._render_initialized:
            return

        import pygame  # local import to avoid dependency when rendering disabled

        self._pygame = pygame
        pygame.init()

        # Headless-safe: "human" will still require a display, but render_mode="rgb_array" works.
        self._screen = pygame.display.set_mode((self.screen_width, self.screen_height))
        self._clock = pygame.time.Clock()

        self._render_initialized = True

    def _world_to_screen(self, x: float, y: float, *, cam_x: float, cam_y: float) -> Tuple[int, int]:
        sx = int((x - cam_x) * self.pixels_per_meter)
        sy = int(self.screen_height - (y - cam_y) * self.pixels_per_meter)
        return sx, sy

    def _draw_polygon(self, pts: Tuple[Tuple[float, float], ...], color: Tuple[int, int, int]) -> None:
        assert self._pygame is not None
        pygame = self._pygame
        pygame.draw.polygon(self._screen, color, pts)

    def _draw(self) -> None:
        if self.render_mode is None:
            return

        self._ensure_pygame()
        assert self._pygame is not None
        pygame = self._pygame
        assert self._screen is not None
        assert self.chassis_body is not None

        # Camera follows the car.
        cam_x = float(self.chassis_body.position.x) - 6.0
        cam_y = self.base_y - 2.0

        # Background
        self._screen.fill((245, 245, 245))

        # Terrain
        if self.terrain_points:
            pts = []
            for (xw, yw) in self.terrain_points:
                sx, sy = self._world_to_screen(xw, yw, cam_x=cam_x, cam_y=cam_y)
                if -50 < sx < self.screen_width + 50 and -50 < sy < self.screen_height + 50:
                    pts.append((sx, sy))
            if len(pts) >= 2:
                pygame.draw.lines(self._screen, (40, 40, 40), False, pts, 3)

        # Car chassis (rotated rectangle)
        chassis_w = 1.1
        chassis_h = 0.38
        angle = float(self.chassis_body.angle)
        cx, cy = float(self.chassis_body.position.x), float(self.chassis_body.position.y)

        # Rectangle corners around center, then rotate.
        corners = [
            (cx - chassis_w / 2.0, cy - chassis_h / 2.0),
            (cx + chassis_w / 2.0, cy - chassis_h / 2.0),
            (cx + chassis_w / 2.0, cy + chassis_h / 2.0),
            (cx - chassis_w / 2.0, cy + chassis_h / 2.0),
        ]
        ca, sa = math.cos(angle), math.sin(angle)
        rot_corners = []
        for (xw, yw) in corners:
            dx, dy = xw - cx, yw - cy
            xr = cx + ca * dx - sa * dy
            yr = cy + sa * dx + ca * dy
            rot_corners.append(self._world_to_screen(xr, yr, cam_x=cam_x, cam_y=cam_y))
        pygame.draw.polygon(self._screen, (30, 130, 230), rot_corners)

        # Wheels
        wheel_radius = 0.33
        for wb in self.wheel_bodies:
            wx, wy = float(wb.position.x), float(wb.position.y)
            sx, sy = self._world_to_screen(wx, wy, cam_x=cam_x, cam_y=cam_y)
            rpx = int(wheel_radius * self.pixels_per_meter)
            pygame.draw.circle(self._screen, (20, 20, 20), (sx, sy), rpx)

        # Lidars (optional visual aid)
        lidar = self._get_lidar_distances()
        forward = Vec2d(math.cos(angle), math.sin(angle))
        origin = Vec2d(cx, cy) + forward * 1.2
        half_fan = math.radians(self.lidar_fan_degrees) / 2.0
        ray_angles = np.linspace(-half_fan, half_fan, self.lidar_rays, dtype=np.float32)
        for dist, rel in zip(lidar, ray_angles):
            ray_dir = Vec2d(math.cos(angle + float(rel)), math.sin(angle + float(rel)))
            end = origin + ray_dir * float(dist)
            ex, ey = float(end.x), float(end.y)
            sx0, sy0 = self._world_to_screen(float(origin.x), float(origin.y), cam_x=cam_x, cam_y=cam_y)
            sx1, sy1 = self._world_to_screen(ex, ey, cam_x=cam_x, cam_y=cam_y)
            pygame.draw.line(self._screen, (200, 50, 50), (sx0, sy0), (sx1, sy1), 1)

        # Step FPS cap
        if self.render_mode == "human":
            pygame.display.flip()
            self._clock.tick(self.metadata["render_fps"])
        else:
            pygame.display.flip()

    def render(self):
        # Gymnasium calls render() for some older wrappers; we already draw in step/reset.
        if self.render_mode == "rgb_array":
            self._draw()
            assert self._pygame is not None
            # Convert surface to RGB array.
            arr = self._pygame.surfarray.array3d(self._screen)
            # arr comes as (w, h, 3); transpose to (h, w, 3)
            return np.transpose(arr, (1, 0, 2))
        return None

    def close(self):
        if self._pygame is not None:
            self._pygame.quit()
        self._pygame = None
        self._screen = None
        self._clock = None
        self._render_initialized = False

