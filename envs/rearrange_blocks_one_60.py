### rearrange_blocks_one
from ._base_task import Base_Task
from .utils import *
import sapien
import numpy as np
from copy import deepcopy


IOU_THRESHOLD = 0.25


class rearrange_blocks_one_60(Base_Task):

    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        # -------------------------------------------------------------
        # 1. Define global color dictionary (same as move_stapler_pad)
        # -------------------------------------------------------------
        colors = {
            "Red": (1, 0, 0),
            "Green": (0, 1, 0),
            "Blue": (0, 0, 1),
            "Yellow": (1, 1, 0),
            "Cyan": (0, 1, 1),
            "Magenta": (1, 0, 1),
            "Black": (0, 0, 0),
            "Gray": (0.5, 0.5, 0.5),
        }

        # randomly sample 1 color
        color_name = np.random.choice(list(colors.keys()), size=1, replace=False)[0]
        # color_name is for block1 & pad1
        self.color_single = (color_name, colors[color_name])

        # -------------------------------------------------------------
        # 2. Randomly spawn 1 block (keep same constraints)
        # -------------------------------------------------------------
        while True:
            block_pose_lst = []

            block_pose = rand_pose(
                xlim=[-0.28, 0.28],
                ylim=[-0.08, 0.05],
                zlim=[0.765],
                qpos=[1, 0, 0, 0],
                ylim_prop=True,
                rotate_rand=True,
                rotate_lim=[0, 0, 0.75],
            )

            def check_block_pose(pose):
                # with 1 block this is trivial, but keep structure
                for j in range(len(block_pose_lst)):
                    if np.sum((pose.p[:2] - block_pose_lst[j].p[:2]) ** 2) < 0.01:
                        return False
                return True

            while (
                abs(block_pose.p[0]) < 0.05
                or np.sum((block_pose.p[:2] - np.array([0, -0.1])) ** 2) < 0.01
                or not check_block_pose(block_pose)
            ):
                block_pose = rand_pose(
                    xlim=[-0.28, 0.28],
                    ylim=[-0.08, 0.05],
                    zlim=[0.765],
                    qpos=[1, 0, 0, 0],
                    ylim_prop=True,
                    rotate_rand=True,
                    rotate_lim=[0, 0, 0.75],
                )

            block_pose_lst.append(deepcopy(block_pose))

            # with 1 block we don't need the "avoid sorted line" check
            break

        size = np.random.uniform(0.015, 0.025)
        half_size = (size, size, size)
        self.block_half_size = half_size

        # create block with random color
        name1, col1 = self.color_single

        self.block1 = create_box(scene=self, pose=block_pose_lst[0], half_size=half_size, color=col1, name="block")

        self.add_prohibit_area(self.block1, padding=0.05)

        self.prohibited_area.append([-0.17, -0.22, 0.17, -0.12])

        # -------------------------------------------------------------
        # 3. Spawn 1 pad matched to the same color
        # -------------------------------------------------------------
        pad_half_size = [size, size, 0.0005]
        y_pad = np.random.uniform(-0.2, -0.13)

        # choose a single x target (roughly center)
        x_target = np.random.uniform(-0.02, 0.02)

        pad_pose = rand_pose(
            xlim=[x_target, x_target],
            ylim=[y_pad, y_pad],
            zlim=[0.74 + self.table_z_bias],
            qpos=[1, 0, 0, 0],
            rotate_rand=False,
        )

        self.pad1 = create_box(scene=self.scene, pose=pad_pose, half_size=pad_half_size, color=col1, name="pad")

        self.add_prohibit_area(self.pad1, padding=0.05)

        self.block1_target_pose = self.pad1.get_pose().p.tolist() + [0, 1, 0, 0]

    def play_once(self):
        self.last_gripper = None

        # unpack color
        name1, _ = self.color_single

        # pick & place
        arm_tag1 = self.pick_and_place_block(self.block1, self.block1_target_pose)

        # info dictionary (minimal 1-block version)
        self.info["info"] = {
            "{A}": f"{name1} block",
            "{D}": f"{name1} pad",
            "{a}": arm_tag1,
        }

        return self.info

    def pick_and_place_block(self, block, target_pose=None):
        block_pose = block.get_pose().p
        arm_tag = ArmTag("left" if block_pose[0] < 0 else "right")

        if self.last_gripper is not None and (self.last_gripper != arm_tag):
            self.move(
                self.grasp_actor(block, arm_tag=arm_tag, pre_grasp_dis=0.09, grasp_dis=0.01),
                self.back_to_origin(arm_tag=arm_tag.opposite),
            )
        else:
            self.move(self.grasp_actor(block, arm_tag=arm_tag, pre_grasp_dis=0.09))

        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.07))

        self.move(
            self.place_actor(
                block,
                target_pose=target_pose,
                arm_tag=arm_tag,
                functional_point_id=0,
                pre_dis=0.09,
                dis=0.02,
                constrain="align",
            )
        )
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.07, move_axis="arm"))

        self.last_gripper = arm_tag
        return str(arm_tag)

    def _iou_block_pad_xy(self, block_pos, pad_pos):
        """
        2D IoU on table plane (x, y) between a block and its pad.
        Both have the same half_size.
        """
        block_pos = np.asarray(block_pos, dtype=np.float32)
        pad_pos = np.asarray(pad_pos, dtype=np.float32)

        bx, by = block_pos[0], block_pos[1]
        px, py = pad_pos[0], pad_pos[1]

        hx = float(self.block_half_size[0])
        hy = float(self.block_half_size[1])

        # block ranges
        b_left   = bx - hx
        b_right  = bx + hx
        b_bottom = by - hy
        b_top    = by + hy

        # pad ranges
        p_left   = px - hx
        p_right  = px + hx
        p_bottom = py - hy
        p_top    = py + hy

        inter_left   = max(b_left, p_left)
        inter_right  = min(b_right, p_right)
        inter_bottom = max(b_bottom, p_bottom)
        inter_top    = min(b_top, p_top)

        inter_w = max(0.0, inter_right - inter_left)
        inter_h = max(0.0, inter_top - inter_bottom)
        inter_area = inter_w * inter_h

        if inter_area <= 0.0:
            return 0.0

        area = (2.0 * hx) * (2.0 * hy)
        union_area = 2.0 * area - inter_area
        if union_area <= 0.0:
            return 0.0

        return float(inter_area / union_area + 1e-8)

    def check_success(self):
        b1_pos = self.block1.get_pose().p
        p1_pos = self.pad1.get_pose().p

        iou_th = IOU_THRESHOLD

        iou1 = self._iou_block_pad_xy(b1_pos, p1_pos)

        z_eps = 0.02
        z_ok = abs(b1_pos[2] - p1_pos[2]) < z_eps

        return (
            iou1 > iou_th
            and z_ok
            and self.is_left_gripper_open()
            and self.is_right_gripper_open()
        )
