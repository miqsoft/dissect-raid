"""Vdev/pool topology detection: synthetic shape tests, then real RAIDZ2 corpus validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from dissect.zfs import label, vdev
from dissect.zfs.exceptions import VdevError
from tests.conftest import open_vdev_stream


def _disk_child(id_: int, guid: int) -> dict:
    return {"type": "disk", "id": id_, "guid": guid, "path": f"/dev/sd{chr(ord('a') + id_)}1"}


def test_parse_simple_disk_leaf():
    node = vdev.parse_vdev_tree({"type": "disk", "id": 0, "guid": 42, "path": "/dev/sda1"})
    assert node.vdev_type == "disk"
    assert node.is_leaf
    assert node.guid == 42
    assert node.raidz_info is None


def test_parse_raidz2_synthetic_tree():
    tree = {
        "type": "raidz",
        "id": 0,
        "guid": 1,
        "ashift": 12,
        "nparity": 2,
        "children": [_disk_child(i, 100 + i) for i in range(5)],
    }
    node = vdev.parse_vdev_tree(tree)
    assert node.vdev_type == "raidz"
    assert not node.is_leaf
    assert len(node.children) == 5

    info = node.raidz_info
    assert info.nparity == 2
    assert info.ndisks == 5
    assert info.level_name == "raidz2"

    leaves = node.iter_leaves()
    assert len(leaves) == 5
    assert all(leaf.vdev_type == "disk" for leaf in leaves)


def test_raidz_info_rejects_too_few_children():
    tree = {
        "type": "raidz",
        "nparity": 2,
        "children": [_disk_child(0, 1), _disk_child(1, 2)],  # 2 children, needs >= 3 for raidz2
    }
    node = vdev.parse_vdev_tree(tree)
    with pytest.raises(VdevError):
        _ = node.raidz_info


def test_raidz_info_requires_nparity_field():
    tree = {"type": "raidz", "children": [_disk_child(0, 1), _disk_child(1, 2), _disk_child(2, 3)]}
    node = vdev.parse_vdev_tree(tree)
    with pytest.raises(VdevError):
        _ = node.raidz_info


def test_pool_info_from_synthetic_config():
    config = {
        "name": "tank",
        "pool_guid": 555,
        "txg": 10,
        "state": 0,
        "vdev_tree": {
            "type": "raidz",
            "ashift": 12,
            "nparity": 1,
            "children": [_disk_child(i, i) for i in range(3)],
        },
    }
    info = vdev.PoolInfo.from_config(config)
    assert info.name == "tank"
    assert info.top_vdev.raidz_info.level_name == "raidz1"
    assert info.describe() == "tank: raidz1 (3 disks, nparity=1, ashift=12)"


def test_pool_info_requires_vdev_tree():
    with pytest.raises(VdevError):
        vdev.PoolInfo.from_config({"name": "tank"})


def test_offline_flag_propagates():
    tree = {
        "type": "raidz",
        "nparity": 1,
        "children": [
            _disk_child(0, 1),
            {**_disk_child(1, 2), "offline": 1},
            _disk_child(2, 3),
        ],
    }
    node = vdev.parse_vdev_tree(tree)
    assert node.children[1].offline is True
    assert node.children[0].offline is False


# --- Real-corpus validation -------------------------------------------------------------
# This is the headline claim: from vdev label data alone (no filesystem parsing),
# correctly identify "this is a 4-disk RAIDZ2 vdev" for the evaluation corpus's real ZFS
# RAIDZ2 corpus (testbed/raidcorpusgen/variants/c4_zfs_raidz2.py: 4 disks, ashift=12).


def test_real_corpus_identifies_4_disk_raidz2(clean_disk_paths: list[Path]):
    stream, size = open_vdev_stream(clean_disk_paths[0])
    labels = label.read_all_labels(stream, size)
    best = label.best_label(labels)

    pool = vdev.PoolInfo.from_config(best.config)
    assert pool.name == "tank"

    info = pool.top_vdev.raidz_info
    assert info is not None, "top vdev was not detected as raidz"
    assert info.nparity == 2
    assert info.ndisks == 4
    assert info.level_name == "raidz2"
    assert pool.top_vdev.ashift == 12

    leaves = pool.top_vdev.iter_leaves()
    assert len(leaves) == 4
    assert {leaf.id for leaf in leaves} == {0, 1, 2, 3}
    assert all(leaf.vdev_type == "disk" for leaf in leaves)
    assert pool.describe() == "tank: raidz2 (4 disks, nparity=2, ashift=12)"


def test_real_corpus_degraded_leaf_flagged_offline(degraded_disk_paths: list[Path]):
    stream, size = open_vdev_stream(degraded_disk_paths[0])
    labels = label.read_all_labels(stream, size)
    pool = vdev.PoolInfo.from_config(label.best_label(labels).config)

    leaves = {leaf.id: leaf for leaf in pool.top_vdev.iter_leaves()}
    assert leaves[1].offline is True
    assert leaves[0].offline is False
    assert leaves[2].offline is False
    assert leaves[3].offline is False
