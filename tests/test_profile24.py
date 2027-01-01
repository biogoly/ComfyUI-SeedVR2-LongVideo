"""Compatibility of the focus profile, its defaults and the v2.4 workflow."""

import json
import unittest

from test_stream import ROOT, package
from longvideo_test import quality


def load(version):
    path = ROOT / "workflows" / f"SeedVR2_LongVideo_RIFE_v{version}.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    return graph, {node["id"]: node for node in graph["nodes"]}


def defaults(cls):
    return {name: options["default"] for name, (_, options) in cls.INPUT_TYPES()["required"].items()}


def configure(**changes):
    inputs = defaults(quality.SeedVR2FocusProfile)
    inputs.update(changes)
    return quality.SeedVR2FocusProfile().configure(**inputs)[0]


class FocusProfileTests(unittest.TestCase):
    def test_default_profile_and_legacy_widget_order(self):
        _, previous = load("2.3")
        _, current = load("2.4")
        old, new = previous[124], current[124]
        self.assertEqual(new["type"], "SeedVR2FocusProfile")
        self.assertEqual(new["properties"]["Node name for S&R"], new["type"])
        self.assertIn(new["type"], package.NODE_DISPLAY_NAME_MAPPINGS)
        node = package.NODE_CLASS_MAPPINGS[new["type"]]
        expected = defaults(node)
        self.assertEqual(list(expected), list(old["widgets_values_named"]) +
                         ["preserve_original_focus", "diagnostic_preview"])
        self.assertEqual(new["widgets_values_named"], expected)
        self.assertEqual(new["widgets_values"], old["widgets_values"] + [True, False])
        self.assertEqual(node().configure(*new["widgets_values"]), node().configure(**expected))
        self.assertEqual(expected["preset"], "Quality")
        self.assertEqual(defaults(quality.SeedVR2QualityProfile), old["widgets_values_named"])

    def test_no_change_to_existing_profiles_or_disabled_controls(self):
        for preset in quality.PRESETS:
            with self.subTest(preset=preset):
                args = defaults(quality.SeedVR2QualityProfile)
                args["preset"] = preset
                old, = quality.SeedVR2QualityProfile().configure(**args)
                self.assertFalse(old.preserve_original_focus)
                self.assertFalse(old.diagnostic_preview)
                self.assertEqual(old, quality.Profile(preset, old.detail, old.face_batch_size, old.reference))
                self.assertEqual(old, configure(preset=preset, preserve_original_focus=False))
                new = configure(preset=preset, diagnostic_preview=True)
                settings = {"processing_scale": .7}
                stage = new.prepare(settings)
                if preset in ("Fast", "Balanced"):
                    self.assertEqual(old, new)
                    self.assertIs(stage, None if preset == "Fast" else new.detail)
                else:
                    self.assertIs(stage, new)
                    self.assertTrue(new.preserve_original_focus)
                    self.assertTrue(new.diagnostic_preview)
                self.assertEqual(settings["processing_scale"], 1. if preset == "Maximum" else .7)

    def test_preview_is_independent_of_focus_and_requires_faces(self):
        for enabled in (False, True):
            p = configure(preserve_original_focus=enabled, diagnostic_preview=not enabled)
            self.assertEqual(p.preserve_original_focus, enabled)
            self.assertEqual(p.diagnostic_preview, not enabled)
        for strength in (0., .45):
            p = configure(face_strength=0., motion_strength=strength, diagnostic_preview=True)
            self.assertFalse(p.preserve_original_focus)
            self.assertFalse(p.diagnostic_preview)
            self.assertIs(p.prepare({}), p if strength else None)

    def test_wiring_and_media_settings_preserved(self):
        previous, old = load("2.3")
        current, nodes = load("2.4")
        self.assertNotEqual(previous["id"], current["id"])
        self.assertEqual(previous["links"], current["links"])
        targets = {dst: nodes[dst]["inputs"][slot]["name"]
                   for _, src, _, dst, slot, kind in current["links"]
                   if src == 124 and kind == "SEEDVR2_PROFILE"}
        self.assertEqual(targets, {114: "profile", 120: "profile"})
        for uid, node in old.items():
            if uid == 124 or node["type"] == "MarkdownNote":
                continue
            with self.subTest(node=uid):
                for key in ("type", "widgets_values", "widgets_values_named"):
                    self.assertEqual(nodes[uid].get(key), node.get(key))

    def test_graph_has_space_for_controls_and_titles(self):
        graph, nodes = load("2.4")
        groups = [group["bounding"] for group in graph["groups"]]
        rects = []
        for uid, node in nodes.items():
            x, y = node["pos"]
            w, h = node["size"]
            self.assertTrue(any(x >= a and y - 30 >= b and x + w <= a + c and y + h <= b + d
                                for a, b, c, d in groups), uid)
            for other, left, top, right, bottom in rects:
                self.assertTrue(x >= right or x + w <= left or y - 30 >= bottom or y + h <= top,
                                (uid, other))
            rects.append((uid, x, y - 30, x + w, y + h))


if __name__ == "__main__":
    unittest.main()
