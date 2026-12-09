from legged_gym.envs.go2.go2_config import GO2RoughCfg, GO2RoughCfgPPO

# Training guide paths, not official contest acceptance or scoring paths.
# A spawn is (x, y, supporting-surface z). Robot base height is added at reset.
STATIONS = {
    'bridge': {'spawn':[-4.05,1.9,0], 'path':[[-3.25,1.9],[-0.25,1.9]]},
    'wall': {'spawn':[-0.05,1.9,0], 'path':[[1.35,1.9]]},
    'stepping_stones': {'spawn':[2.9,1.9,.2], 'path':[[5.6,1.9]]},
    'tires': {'spawn':[-3.4,-1.85,0], 'path':[[-.3,-1.85]]},
    'height_frame': {'spawn':[.55,-2.65,0], 'path':[[.55,-.95]]},
    'slalom': {'spawn':[2.4,-1.95,0],
               'path':[[2.85,-2.25],[3.75,-1.65],[4.65,-2.25],[5.85,-1.95],
                       [5.25,-1.05],[5.85,-.15],[5.55,.25]]},
    'rubble_pit': {'spawn':[-5.95,-.05,0], 'path':[[-5.95,1.9],[-4.75,1.9]]},
    'ditch': {'spawn':[-6.75,-1.0,0], 'path':[[-5.3,-1.0],[-4.2,-1.0],[-4.2,-2.65]]},
    'flat': {'spawn':[0,0,0], 'path':[[1.6,0]]},
}


class RC2027Go2Cfg(GO2RoughCfg):
    class env(GO2RoughCfg.env):
        num_envs = 8
        episode_length_s = 20

    class terrain(GO2RoughCfg.terrain):
        mesh_type = 'rc2027'
        curriculum = False
        measure_heights = False
        static_friction = .8
        dynamic_friction = .8

    class course:
        station = 'all'
        tile_spacing = [18.,10.]
        spawn_jitter = .025
        command_speed = .35
        waypoint_radius = .18

    class commands(GO2RoughCfg.commands):
        heading_command = False
        curriculum = False

    class domain_rand(GO2RoughCfg.domain_rand):
        push_robots = False

    class rewards(GO2RoughCfg.rewards):
        only_positive_rewards = False
        class scales(GO2RoughCfg.rewards.scales):
            termination = -2.
            route_progress = 2.
            waypoint = 5.

    class viewer(GO2RoughCfg.viewer):
        pos = [9.,-10.,11.]
        lookat = [0.,0.,0.]


class RC2027Go2CfgPPO(GO2RoughCfgPPO):
    class runner(GO2RoughCfgPPO.runner):
        experiment_name = 'rc2027_go2'
        run_name = 'all'
        max_iterations = 1500
        save_interval = 50
