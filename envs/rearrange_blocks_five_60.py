### rearrange_blocks_five
from ._base_task import Base_Task
from .utils import *
import sapien
import numpy as np
from copy import deepcopy


IOU_THRESHOLD = 0.6


class rearrange_blocks_five_60(Base_Task):

    def setup_demo(self, **kwags):
        rel=super()._init_task_env_(**kwags)
        if(rel):
            return True
        else:
            return False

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

        # randomly sample 5 distinct colors
        color_names = np.random.choice(list(colors.keys()), size=5, replace=False)
        # maps:
        #   color_names[0] = name for block1 & pad1
        #   ...
        #   color_names[4] = for block5 & pad5
        self.color_quintet = [
            (color_names[i], colors[color_names[i]])
            for i in range(5)
        ]

        # -------------------------------------------------------------
        # 2. Randomly spawn 5 blocks
        # -------------------------------------------------------------
        while True:
            block_pose_lst = []
            for i in range(5):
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
                    for j in range(len(block_pose_lst)):
                        if np.sum((pose.p[:2] - block_pose_lst[j].p[:2]) ** 2) < 0.01:
                            return False
                    return True
                cnt=0
                while (
                    abs(block_pose.p[0]) < 0.05
                    or np.sum((block_pose.p[:2] - np.array([0, -0.1])) ** 2) < 0.01
                    or not check_block_pose(block_pose)
                ):
                    cnt += 1
                    block_pose = rand_pose(
                        xlim=[-0.28, 0.28],
                        ylim=[-0.08, 0.05],
                        zlim=[0.765],
                        qpos=[1, 0, 0, 0],
                        ylim_prop=True,
                        rotate_rand=True,
                        rotate_lim=[0, 0, 0.75],
                    )
                    if(cnt>500000):
                        cnt=0
                        print("Failed to generate valid block pose after many attempts.")
                        return False

                block_pose_lst.append(deepcopy(block_pose))

            # avoid a trivial line of blocks sorted in x with almost same y
            eps_x = 0.12
            eps_y = 0.03
            xy = np.array([p.p[:2] for p in block_pose_lst])
            # sort by x
            order = np.argsort(xy[:, 0])
            xy_sorted = xy[order]
            # check y almost equal and strictly increasing x
            same_y = np.all(np.abs(xy_sorted[:, 1] - xy_sorted[0, 1]) < eps_y)
            incr_x = np.all(np.diff(xy_sorted[:, 0]) > 0) and np.all(
                np.diff(xy_sorted[:, 0]) < eps_x
            )
            if same_y and incr_x:
                continue
            break

        size = np.random.uniform(0.015, 0.025)
        half_size = (size, size, size)
        self.block_half_size = half_size

        # create blocks with random colors
        (name1, col1), (name2, col2), (name3, col3), (name4, col4), (name5, col5) = self.color_quintet

        self.block1 = create_box(scene=self, pose=block_pose_lst[0], half_size=half_size, color=col1, name="block")
        self.block2 = create_box(scene=self, pose=block_pose_lst[1], half_size=half_size, color=col2, name="block")
        self.block3 = create_box(scene=self, pose=block_pose_lst[2], half_size=half_size, color=col3, name="block")
        self.block4 = create_box(scene=self, pose=block_pose_lst[3], half_size=half_size, color=col4, name="block")
        self.block5 = create_box(scene=self, pose=block_pose_lst[4], half_size=half_size, color=col5, name="block")

        self.add_prohibit_area(self.block1, padding=0.05)
        self.add_prohibit_area(self.block2, padding=0.05)
        self.add_prohibit_area(self.block3, padding=0.05)
        self.add_prohibit_area(self.block4, padding=0.05)
        self.add_prohibit_area(self.block5, padding=0.05)

        self.prohibited_area.append([-0.17, -0.22, 0.17, -0.12])

        # -------------------------------------------------------------
        # 3. Spawn 5 pads matched to the same 5 colors
        # -------------------------------------------------------------
        pad_half_size = [size, size, 0.0005]
        y_pad = np.random.uniform(-0.2, -0.13)

        # sample x positions (spread in x, similar to ranking tasks)
        x_targets = [
            np.random.uniform(-0.18, -0.14),
            np.random.uniform(-0.10, -0.06),
            np.random.uniform(-0.02, 0.02),
            np.random.uniform(0.06, 0.10),
            np.random.uniform(0.14, 0.18),
        ]

        pad_poses = []
        for x in x_targets:
            pose = rand_pose(
                xlim=[x, x],
                ylim=[y_pad, y_pad],
                zlim=[0.74 + self.table_z_bias],
                qpos=[1, 0, 0, 0],
                rotate_rand=False,
            )
            pad_poses.append(pose)

        # create pads
        self.pad1 = create_box(scene=self.scene, pose=pad_poses[0], half_size=pad_half_size, color=col1, name="pad")
        self.pad2 = create_box(scene=self.scene, pose=pad_poses[1], half_size=pad_half_size, color=col2, name="pad")
        self.pad3 = create_box(scene=self.scene, pose=pad_poses[2], half_size=pad_half_size, color=col3, name="pad")
        self.pad4 = create_box(scene=self.scene, pose=pad_poses[3], half_size=pad_half_size, color=col4, name="pad")
        self.pad5 = create_box(scene=self.scene, pose=pad_poses[4], half_size=pad_half_size, color=col5, name="pad")

        self.add_prohibit_area(self.pad1, padding=0.05)
        self.add_prohibit_area(self.pad2, padding=0.05)
        self.add_prohibit_area(self.pad3, padding=0.05)
        self.add_prohibit_area(self.pad4, padding=0.05)
        self.add_prohibit_area(self.pad5, padding=0.05)

        self.block1_target_pose = self.pad1.get_pose().p.tolist() + [0, 1, 0, 0]
        self.block2_target_pose = self.pad2.get_pose().p.tolist() + [0, 1, 0, 0]
        self.block3_target_pose = self.pad3.get_pose().p.tolist() + [0, 1, 0, 0]
        self.block4_target_pose = self.pad4.get_pose().p.tolist() + [0, 1, 0, 0]
        self.block5_target_pose = self.pad5.get_pose().p.tolist() + [0, 1, 0, 0]

        return True

    def play_once(self):
        self.last_gripper = None

        # unpack sampled colors (list of 5 tuples)
        # self.color_quintet = [(name1, col1), ..., (name5, col5)]
        name1, _ = self.color_quintet[0]
        name2, _ = self.color_quintet[1]
        name3, _ = self.color_quintet[2]
        name4, _ = self.color_quintet[3]
        name5, _ = self.color_quintet[4]

        # pick & place 5 blocks
        arm_tag1 = self.pick_and_place_block(self.block1, self.block1_target_pose)
        arm_tag2 = self.pick_and_place_block(self.block2, self.block2_target_pose)
        arm_tag3 = self.pick_and_place_block(self.block3, self.block3_target_pose)
        arm_tag4 = self.pick_and_place_block(self.block4, self.block4_target_pose)
        arm_tag5 = self.pick_and_place_block(self.block5, self.block5_target_pose)

        # info dictionary (extended to 5 blocks / 5 pads)
        self.info["info"] = {
            "{A}": f"{name1} block",
            "{B}": f"{name2} block",
            "{C}": f"{name3} block",
            "{D}": f"{name4} block",
            "{E}": f"{name5} block",

            "{F}": f"{name1} pad",
            "{G}": f"{name2} pad",
            "{H}": f"{name3} pad",
            "{I}": f"{name4} pad",
            "{J}": f"{name5} pad",

            "{a}": arm_tag1,
            "{b}": arm_tag2,
            "{c}": arm_tag3,
            "{d}": arm_tag4,
            "{e}": arm_tag5,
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
        b2_pos = self.block2.get_pose().p
        b3_pos = self.block3.get_pose().p
        b4_pos = self.block4.get_pose().p
        b5_pos = self.block5.get_pose().p

        p1_pos = self.pad1.get_pose().p
        p2_pos = self.pad2.get_pose().p
        p3_pos = self.pad3.get_pose().p
        p4_pos = self.pad4.get_pose().p
        p5_pos = self.pad5.get_pose().p

        iou_th = IOU_THRESHOLD

        iou1 = self._iou_block_pad_xy(b1_pos, p1_pos)
        iou2 = self._iou_block_pad_xy(b2_pos, p2_pos)
        iou3 = self._iou_block_pad_xy(b3_pos, p3_pos)
        iou4 = self._iou_block_pad_xy(b4_pos, p4_pos)
        iou5 = self._iou_block_pad_xy(b5_pos, p5_pos)

        z_eps = 0.02
        z_ok = (
            abs(b1_pos[2] - p1_pos[2]) < z_eps
            and abs(b2_pos[2] - p2_pos[2]) < z_eps
            and abs(b3_pos[2] - p3_pos[2]) < z_eps
            and abs(b4_pos[2] - p4_pos[2]) < z_eps
            and abs(b5_pos[2] - p5_pos[2]) < z_eps
        )

        return (
            iou1 > iou_th
            and iou2 > iou_th
            and iou3 > iou_th
            and iou4 > iou_th
            and iou5 > iou_th
            and z_ok
            and self.is_left_gripper_open()
            and self.is_right_gripper_open()
        )
