class G1:
    def __init__(self, cfg):
        self.robot_type = cfg['robot_type']
        self.robot_name = cfg['robot_name']
        self.is_coupled = False
        self.default_root_pos = list(cfg['default_root_pos'])
        self.default_root_rot = list(cfg['default_root_rot'])
        self.entity_origin_pose = self.default_root_pos + self.default_root_rot
        self.base_link = 'pelvis'
        self.camera = None
        self.articulation_cfg = None
