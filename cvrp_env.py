import numpy as np


class MultiRobotEnv:

    def __init__(self, robot_limits=(2, 3, 4), grid_size=(10, 10), n_targets=8, max_steps=100, max_speed=1.0, pickup_radius=0.55, collision_radius=0.35, dynamic=True, gamma=0.99):

        self.robot_limits = np.asarray(robot_limits, dtype=np.int32)
        self.n_robots = len(self.robot_limits)
        self.n_targets = n_targets

        self.grid_size = np.asarray(grid_size, dtype=np.float32) - 1
        self.bay_pos = self.grid_size / 2
        self.depot_pos = [self.bay_pos]

        self.max_steps = max_steps
        self.max_speed = max_speed

        self.pickup_radius = pickup_radius
        self.collision_radius = collision_radius

        self.dynamic = dynamic
        self.gamma = gamma

        self.action_dim = 2
        self.obs_dim = 7 + 4 * (self.n_robots - 1) + 4 * n_targets

        self.reset()

    def reset(self, seed=None):

        self.rng = np.random.default_rng(seed)

        # All vehicles start at the depot with empty loads
        self.robot_positions = np.tile(self.bay_pos, (self.n_robots, 1)).copy()

        self.robot_loads = np.zeros(self.n_robots, dtype=np.int32)

        # Generate possible target locations
        points = np.array([
            (y, x)
            for y in range(int(self.grid_size[0]) + 1)
            for x in range(int(self.grid_size[1]) + 1)
            if np.linalg.norm(np.array([y, x]) - self.bay_pos) > 1.0
        ], dtype=np.float32)

        # Randomly select target locations
        self.target_pos = points[self.rng.choice(len(points), self.n_targets, replace=False)]

        # Generate resource quantities
        self.demands = self.rng.integers(1, min(2, int(self.robot_limits.min())) + 1, size=self.n_targets)

        # Determine when requests become available
        self.release = np.zeros(self.n_targets, dtype=int)

        if self.dynamic:
            self.release[self.n_targets // 2:] = self.rng.integers(1, max(2, self.max_steps // 4 + 1), size=self.n_targets - self.n_targets // 2)

        # Randomize internal target order
        order = self.rng.permutation(self.n_targets)

        self.target_pos = self.target_pos[order]
        self.demands = self.demands[order]
        self.release = self.release[order]

        # Target status:
        # -1 = unreleased
        #  0 = available
        #  1 = collected and in a vehicle
        #  2 = delivered
        self.status = np.where(self.release == 0, 0, -1)

        self.owner = np.full(self.n_targets, -1, dtype=int)

        # Reset evaluation metrics
        self.step_count = 0
        self.distance = np.zeros(self.n_robots)
        self.collision_count = 0

        self.delivered_at = np.full(self.n_targets, -1, dtype=int)

        self.paths = [self.robot_positions.copy()]
        self.done = False

        return self._get_obs_list()

    def available(self, i):

        # Return available requests that fit within the vehicle's remaining carrying capacity
        return np.flatnonzero((self.status == 0) & (self.demands <= self.robot_limits[i] - self.robot_loads[i]))

    def _get_obs_list(self):

        result = []
        scale = float(self.robot_limits.max())

        for i, pos in enumerate(self.robot_positions):

            # Vehicle's own information
            obs = [
                *(pos / self.grid_size),
                self.robot_loads[i] / scale,
                self.robot_limits[i] / scale,
                *((self.bay_pos - pos) / self.grid_size),
                1 - self.step_count / self.max_steps
            ]

            # Information about other vehicles
            for j, other in enumerate(self.robot_positions):

                if j != i:
                    obs.extend([
                        *((other - pos) / self.grid_size),
                        self.robot_loads[j] / scale,
                        self.robot_limits[j] / scale
                    ])

            # Information about targets

            remaining_capacity = (self.robot_limits[i] - self.robot_loads[i])

            # Sort targets based on:
            # 1. Whether the target is available
            # 2. Whether the target fits in the vehicle
            # 3. Distance from the vehicle
            #
            # Available, feasible, nearby targets appear first.

            target_order = sorted(
                range(self.n_targets),
                key=lambda k: (
                    self.status[k] != 0,

                    self.demands[k] > remaining_capacity,

                    np.linalg.norm(self.target_pos[k] - pos)
                )
            )

            for k in target_order:

                target = self.target_pos[k]

                if self.status[k] == 0:
                    obs.extend([
                        *((target - pos) / self.grid_size),
                        self.demands[k] / scale,
                        1.0
                    ])

                else:
                    # Hide unavailable and future requests
                    obs.extend([0., 0., 0., 0.])

            result.append(np.asarray(obs, dtype=np.float32))

        return result

    def _potential(self):
        # Provide dense reward feedback for approaching feasible requests or the depot.
        phi = np.zeros(self.n_robots)

        for i, pos in enumerate(self.robot_positions):

            candidates = self.available(i)

            distances = [np.linalg.norm(pos - self.target_pos[k]) for k in candidates]

            # Returning to the depot is an option when loaded or when no feasible requests are available.
            if self.robot_loads[i] > 0 or not distances:
                distances.append(np.linalg.norm(pos - self.bay_pos))

            # Potential-based reward shaping
            phi[i] = -1.0 * min(distances)

        return phi

    def step(self, action_list):

        if self.done:
            raise RuntimeError('Reset before stepping a finished episode.')

        actions = np.asarray(action_list, dtype=np.float32)

        if (actions.shape != (self.n_robots, 2) or not np.isfinite(actions).all()):
            raise ValueError('Expected finite actions of shape (n_robots, 2).')

        # Calculate potential before movement
        old_phi = self._potential()

        actions = np.clip(actions, -1., 1.)

        # Normalize actions to enforce the maximum speed
        actions /= np.maximum(1., np.linalg.norm(actions, axis=1, keepdims=True))

        # Update positions and enforce grid boundaries
        new = np.clip(self.robot_positions + actions * self.max_speed, 0, self.grid_size)

        # Calculate distance traveled
        moved = np.linalg.norm(new - self.robot_positions, axis=1)

        self.distance += moved
        self.robot_positions = new
        self.step_count += 1

        # Distance and timestep penalties
        individual = -0.035 * moved - 0.01

        for i in range(self.n_robots):

            for j in range(i + 1, self.n_robots):

                # Vehicles sharing the depot do not receive
                # collision penalties.
                both_at_depot = (np.linalg.norm(new[i] - self.bay_pos) <= self.pickup_radius and np.linalg.norm(new[j] - self.bay_pos) <= self.pickup_radius)

                if (not both_at_depot and np.linalg.norm(new[i] - new[j]) < self.collision_radius):
                    self.collision_count += 1

                    individual[i] -= 0.15
                    individual[j] -= 0.15

        self.status[(self.status == -1) &(self.release <= self.step_count)] = 0

        pairs = []

        for i in range(self.n_robots):

            for k in self.available(i):

                d = np.linalg.norm(new[i] - self.target_pos[k])

                if d <= self.pickup_radius:

                    pairs.append((d, self.rng.random(), i, k))

        # Resolve simultaneous pickup attempts by proximity
        picked = set()

        for _, _, i, k in sorted(pairs):

            if (
                i not in picked
                and self.status[k] == 0
                and (
                    self.robot_loads[i] + self.demands[k]
                    <= self.robot_limits[i]
                )
            ):

                self.status[k] = 1
                self.owner[k] = i

                self.robot_loads[i] += self.demands[k]

                picked.add(i)

                # Pickup reward
                individual[i] += 1.0

        for i in range(self.n_robots):

            if (
                self.robot_loads[i] > 0
                and np.linalg.norm(
                    new[i] - self.bay_pos
                ) <= self.pickup_radius
            ):

                carried = (
                    (self.status == 1) &
                    (self.owner == i)
                )

                self.status[carried] = 2

                self.delivered_at[carried] = (
                    self.step_count
                )

                # Delivery reward per resource unit
                individual[i] += (
                    5.0 * self.robot_loads[i]
                )

                # Empty the vehicle
                self.robot_loads[i] = 0

        all_home = np.all(
            np.linalg.norm(
                new - self.bay_pos,
                axis=1
            ) <= self.pickup_radius
        )

        success = bool(
            np.all(self.status == 2)
            and all_home
        )

        self.done = (
            success
            or self.step_count >= self.max_steps
        )

        if success:

            # Completion bonus
            individual += 5.0

        elif self.done:

            # Penalize undelivered resources at timeout
            individual -= (
                2.0 *
                float(self.demands[self.status != 2].sum())
                / self.n_robots
            )

        rewards = (
            0.5 * individual
            + 0.5 * individual.mean()
        )

        # Potential-based reward shaping
        new_phi = (
            np.zeros(self.n_robots)
            if self.done
            else self._potential()
        )

        rewards += self.gamma * new_phi - old_phi

        self.paths.append(new.copy())

        info = self.metrics()

        return (
            self._get_obs_list(),
            rewards.astype(np.float32),
            [self.done] * self.n_robots,
            info
        )

    def metrics(self):

        delivered = self.status == 2

        return dict(

            delivered_requests=int(delivered.sum()),

            total_requests=int(self.n_targets),

            delivered_units=int(
                self.demands[delivered].sum()
            ),

            total_units=int(self.demands.sum()),

            service_rate=float(delivered.mean()),

            distance=float(self.distance.sum()),

            steps=self.step_count,

            collisions=self.collision_count,

            mean_delivery_delay=(
                float(
                    np.mean(
                        self.delivered_at[delivered]
                        - self.release[delivered]
                    )
                )
                if delivered.any()
                else float('nan')
            ),

            success=int(
                delivered.all()
                and np.all(
                    np.linalg.norm(
                        self.robot_positions - self.bay_pos,
                        axis=1
                    ) <= self.pickup_radius
                )
            )
        )