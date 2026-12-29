import argparse
import csv
import json
import random
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cvrp_env import MultiRobotEnv
from maddpg import MADDPG
import copy

# Hyperparameters tuned

N_EPISODES = 1000
MAX_STEPS = 100

ACTOR_LR = 0.0001
CRITIC_LR = 0.0005
GAMMA = 0.99
TAU = 0.005

BUFFER_SIZE = 100000
BATCH_SIZE = 128
WARMUP = 5000
UPDATE_EVERY = 2

NOISE_START = 0.5
NOISE_MIN = 0.1
NOISE_DECAY_FRACTION = 1.0
GUIDED_WARMUP_PROB = 0.8
GUIDED_NOISE = 0.1
GUIDED_DECAY_FRACTION = 0.6

GRID_SIZE = (10, 10)
N_TARGETS = 8
ROBOT_LIMITS = [2, 3, 4]
MAX_SPEED = 1.0
PICKUP_RADIUS = 1.0
COLLISION_RADIUS = 0.35
DYNAMIC_REQUESTS = True

TRAIN_SEEDS = [123]
TEST_EPISODES = 30

VALIDATION_INTERVAL = 25
VALIDATION_EPISODES = 20

def greedy(env, coordinated=True):
    # Nearest feasible pickup; coordinated variant reserves targets per step.
    actions = []
    reserved = set()
    for i, pos in enumerate(env.robot_positions):
        candidates = [k for k in env.available(i) if k not in reserved]
        goal = env.bay_pos
        if candidates:
            k = min(candidates, key=lambda j: np.linalg.norm(env.target_pos[j]-pos))
            goal = env.target_pos[k]
            if coordinated:
                reserved.add(k)
        delta = (goal-pos)/env.max_speed
        actions.append(delta/max(1., np.linalg.norm(delta)))
    return actions


def make_env(args):
    return MultiRobotEnv(
        robot_limits=args.capacities,
        grid_size=GRID_SIZE,
        n_targets=args.targets,
        max_steps=args.max_steps,
        max_speed=MAX_SPEED,
        pickup_radius=PICKUP_RADIUS,
        collision_radius=COLLISION_RADIUS,
        dynamic=not args.static,
        gamma=GAMMA
    )


def make_agent(env):
    return MADDPG(
        env.n_robots,
        [env.obs_dim] * env.n_robots,
        [env.action_dim] * env.n_robots,
        actor_lr=ACTOR_LR,
        critic_lr=CRITIC_LR,
        gamma=GAMMA,
        tau=TAU,
        buffer_size=BUFFER_SIZE,
        batch_size=BATCH_SIZE
    )


def train(args, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = make_env(args)
    model = make_agent(env)
    history = []
    best_score = None
    best_actors = None
    best_episode = 0

    validation_seeds = list(range(2_000_000_000, 2_000_000_000 + VALIDATION_EPISODES))
    for ep in range(args.episodes):
        # Training and test scenario seeds are disjoint.
        obs = env.reset(seed=int(rng.integers(0, 1_000_000_000)))
        noise = max(NOISE_MIN, NOISE_START * (1 - ep / max(1, args.episodes * NOISE_DECAY_FRACTION)))
        total_reward = 0.
        for step in range(env.max_steps):
            # Use greedy guidance during warmup, then gradually reduce it.
            in_warmup = len(model.buffer) < args.warmup

            if in_warmup:
                guided_prob = GUIDED_WARMUP_PROB
            else:
                guided_prob = max(0.0, GUIDED_WARMUP_PROB * (1 - ep / max(1, args.episodes * GUIDED_DECAY_FRACTION)))

            if rng.random() < guided_prob:
                actions = np.array(greedy(env, coordinated=True), dtype=np.float32)
                actions += rng.normal(0, GUIDED_NOISE, size=actions.shape).astype(np.float32)
                actions = np.clip(actions, -1.0, 1.0)

            elif in_warmup:
                # Random exploration during warmup.
                actions = rng.uniform(-1, 1, (env.n_robots, env.action_dim))

            else:
                # MADDPG actor actions with exploration noise.
                actions = model.get_actions(obs, noise_scale=noise)

            next_obs, rewards, dones, info = env.step(actions)
            model.store_transition(obs, actions, rewards, next_obs, dones)
            if len(model.buffer) >= args.warmup and step % args.update_every == 0:
                model.update()
            total_reward += float(rewards.sum())
            obs = next_obs
            if all(dones):
                break
        history.append(dict(episode=ep+1, reward=total_reward, noise=noise, **info))


        if ((ep + 1) % VALIDATION_INTERVAL == 0 or ep + 1 == args.episodes):
            # Preserve the training random number generator state
            rng_state = np.random.get_state()

            validation_rows, _ = evaluate(
                args,
                model,
                "MADDPG",
                seed,
                validation_seeds
            )

            np.random.set_state(rng_state)

            service = np.mean([
                row["service_rate"]
                for row in validation_rows
            ])

            success = np.mean([
                row["success"]
                for row in validation_rows
            ])

            distance = np.mean([
                row["distance"]
                for row in validation_rows
            ])

            score = (service, success, -distance)

            if best_score is None or score > best_score:
                best_score = score
                best_episode = ep + 1

                best_actors = [
                    copy.deepcopy(actor.state_dict())
                    for actor in model.actors
                ]

                print(
                    f"New best model at episode {best_episode} | "
                    f"Service: {service:.1%} | "
                    f"Success: {success:.1%} | "
                    f"Distance: {distance:.2f}"
                )
        
        if (ep+1) % max(1, min(50,args.episodes//5)) == 0 or ep+1 == args.episodes:
            recent = history[-50:]
            print(f'Seed {seed} | episode {ep+1}/{args.episodes} | '
                  f'reward {np.mean([x["reward"] for x in recent]):.2f} | '
                  f'service {np.mean([x["service_rate"] for x in recent]):.1%}', flush=True)

    if best_actors is not None:
        for actor, state in zip(model.actors, best_actors):
            actor.load_state_dict(state)

        print(f"Restored best model from episode {best_episode}")
    return model, history


def evaluate(args, model, strategy, seed, test_seeds):
    env = make_env(args)
    rows = []
    example = None
    for test_seed in test_seeds:
        obs = env.reset(seed=test_seed)
        reward = 0.
        for _ in range(env.max_steps):
            if strategy == 'MADDPG':
                actions = model.get_actions(obs, noise_scale=0.0)
            else:
                actions = greedy(env, coordinated=strategy == 'Coordinated greedy')
            obs, rewards, dones, info = env.step(actions)
            reward += float(rewards.sum())
            if all(dones):
                break
        rows.append(dict(strategy=strategy, train_seed=seed, test_seed=test_seed,
                         reward=reward, **info))
        if example is None:
            example = dict(paths=np.array(env.paths), targets=env.target_pos.copy(),
                           depot=env.bay_pos.copy(), delivered=env.status==2,
                           demands=env.demands.copy(), info=info)
    return rows, example


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def visualize(out, histories, rows, examples):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for seed, history in histories.items():
        for ax, key, title in zip(axes, ('reward','service_rate'), ('Training reward','Training service rate')):
            y = np.array([r[key] for r in history])
            window = min(30, len(y))
            smooth = np.convolve(y, np.ones(window)/window, mode='valid')
            ax.plot(np.arange(window,len(y)+1), smooth, label=f'Seed {seed}')
            ax.set(xlabel='Episode',title=title)
            ax.legend()
    axes[1].set_ylim(0,1.02)
    fig.tight_layout(); fig.savefig(out/'training.png',dpi=180); plt.close(fig)

    names = ['Independent greedy','Coordinated greedy','MADDPG']
    summary = []
    for name in names:
        subset = [r for r in rows if r['strategy']==name]
        row = dict(strategy=name, evaluations=len(subset))
        for key in ('service_rate','success','delivered_units','distance','steps','collisions','mean_delivery_delay'):
            values = np.asarray([r[key] for r in subset],dtype=float)
            finite = values[np.isfinite(values)]
            row[key+'_mean'] = float(finite.mean()) if len(finite) else float('nan')
            row[key+'_std'] = float(finite.std(ddof=1)) if len(finite)>1 else float('nan')
        summary.append(row)
    write_csv(out/'summary.csv',summary)
    fig, axes = plt.subplots(2,2,figsize=(10,8))
    for ax,key,title in zip(axes.flat,('service_rate','success','distance','collisions'),
                           ('Delivered requests (%)','Complete routes (%)','Distance traveled (grid units)','Collision events')):
        factor = 100 if key in ('service_rate','success') else 1
        means = [r[key+'_mean']*factor for r in summary]
        errors = [r[key+'_std']*factor if np.isfinite(r[key+'_std']) else 0 for r in summary]
        ax.bar(['Independent\ngreedy','Coordinated\ngreedy','MADDPG'],means,yerr=errors,capsize=4)
        ax.set_title(title); ax.grid(axis='y',alpha=.2)
        if factor==100: ax.set_ylim(0, max(105,max(m+e for m,e in zip(means,errors))+3))
    fig.suptitle('Held-out routing scenarios (mean ± standard deviation)')
    fig.tight_layout(); fig.savefig(out/'results.png',dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1,len(examples),figsize=(5*len(examples),5),squeeze=False)
    for ax,(name,data) in zip(axes.flat,examples.items()):
        targets, delivered = data['targets'],data['delivered']
        ax.scatter(targets[delivered,1],targets[delivered,0],marker='o',label='Delivered',facecolors='none',edgecolors='green',s=70)
        ax.scatter(targets[~delivered,1],targets[~delivered,0],marker='x',label='Unserved',color='red',s=60)
        for j,(y,x) in enumerate(targets): ax.annotate(str(data['demands'][j]),(x,y),xytext=(5,4),textcoords='offset points',fontsize=8)
        depot=data['depot']; ax.scatter(depot[1],depot[0],marker='s',color='black',s=80,label='Depot',zorder=5)
        for i in range(data['paths'].shape[1]):
            p=data['paths'][:,i]; ax.plot(p[:,1],p[:,0],alpha=.8,label=f'Vehicle {i+1}')
        ax.set(xlim=(-.5,9.5),ylim=(-.5,9.5),aspect='equal',xlabel='x',ylabel='y',title=f'{name}\n{data["info"]["delivered_requests"]}/{data["info"]["total_requests"]} delivered')
        ax.grid(alpha=.2); ax.legend(fontsize=7,loc='upper left')
    fig.suptitle('Same held-out request scenario; labels indicate pickup quantities')
    fig.tight_layout(); fig.savefig(out/'routes.png',dpi=180); plt.close(fig)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument('--episodes', type=int, default=N_EPISODES)
    p.add_argument('--seeds', type=int, nargs='+', default=TRAIN_SEEDS)
    p.add_argument('--test-episodes', type=int, default=TEST_EPISODES)

    p.add_argument('--targets', type=int, default=N_TARGETS)
    p.add_argument('--capacities', type=int, nargs='+', default=ROBOT_LIMITS)
    p.add_argument('--max-steps', type=int, default=MAX_STEPS)

    p.add_argument('--warmup', type=int, default=WARMUP)
    p.add_argument('--update-every', type=int, default=UPDATE_EVERY)

    p.add_argument('--static', action='store_true',
                default=not DYNAMIC_REQUESTS,
                help='All requests available at reset')

    p.add_argument('--smoke', action='store_true',
                help='Tiny functional test; not a performance experiment')

    p.add_argument('--output', type=Path, default=Path('results'))

    args = p.parse_args()
    if args.smoke:
        args.episodes = 3
        args.test_episodes = 2
        args.warmup = BATCH_SIZE
        args.max_steps = 45

    if (
        min(args.episodes, args.test_episodes, args.targets, args.max_steps, args.update_every, *args.capacities) < 1
        or args.targets > 90
        or args.warmup < BATCH_SIZE
        or args.warmup > BUFFER_SIZE
    ):
        p.error(
            f'Use positive settings, at most 90 targets, '
            f'and warmup between {BATCH_SIZE} and {BUFFER_SIZE}.'
        )
    torch.set_num_threads(1)
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    test_seeds=list(range(1_000_000_000,1_000_000_000+args.test_episodes))
    config=vars(args).copy(); config.update(output=str(out),torch=str(torch.__version__),numpy=np.__version__,test_seeds=test_seeds)
    # Record the constants as well as effective command-line settings.
    config.update(
        actor_lr=ACTOR_LR, critic_lr=CRITIC_LR,
        gamma=GAMMA, tau=TAU,
        buffer_size=BUFFER_SIZE, batch_size=BATCH_SIZE,
        noise_start=NOISE_START, noise_min=NOISE_MIN,
        noise_decay_fraction=NOISE_DECAY_FRACTION,
        guided_warmup_prob=GUIDED_WARMUP_PROB,
        guided_noise=GUIDED_NOISE,
        guided_decay_fraction=GUIDED_DECAY_FRACTION,
        grid_size=GRID_SIZE, max_speed=MAX_SPEED,
        pickup_radius=PICKUP_RADIUS, collision_radius=COLLISION_RADIUS,
        validation_interval=VALIDATION_INTERVAL,
        validation_episodes=VALIDATION_EPISODES,
        validation_seeds=list(range(2_000_000_000,
                                    2_000_000_000 + VALIDATION_EPISODES))
    )
    (out/'config.json').write_text(json.dumps(config,indent=2))
    rows,examples,histories=[],{},{}
    for name in ('Independent greedy','Coordinated greedy'):
        data,example=evaluate(args,None,name,'baseline',test_seeds)
        rows.extend(data); examples[name]=example
    for seed in args.seeds:
        model, history=train(args,seed)
        histories[seed]=history
        write_csv(out/f'training_{seed}.csv',history)
        model.save(out/f'actors_{seed}.pt')
        data,example=evaluate(args,model,'MADDPG',seed,test_seeds)
        rows.extend(data); examples.setdefault('MADDPG',example)
    write_csv(out/'evaluation.csv',rows)
    summary=visualize(out,histories,rows,examples)
    for row in summary:
        print(f'{row["strategy"]}: service={row["service_rate_mean"]:.1%}, '
              f'success={row["success_mean"]:.1%}, distance={row["distance_mean"]:.2f}')
    print(f'Outputs saved to {out.resolve()}')


if __name__=='__main__':
    main()