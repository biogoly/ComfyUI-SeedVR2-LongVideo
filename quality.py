"""Preset selection is resolved before planning either GPU's SeedVR2 work."""

from dataclasses import dataclass, replace

from .detail import DetailSettings


PRESETS = ("Fast", "Balanced", "Quality", "Crowd", "Maximum")


@dataclass(frozen=True)
class Profile:
    preset: str
    detail: DetailSettings
    face_batch_size: int
    reference: bool
    preserve_original_focus: bool = False
    diagnostic_preview: bool = False

    @property
    def enhanced(self):
        return self.preset in ("Quality", "Crowd", "Maximum")

    @property
    def tiled(self):
        return self.preset in ("Crowd", "Maximum")

    def prepare(self, settings):
        if self.preset == "Maximum":
            settings["processing_scale"] = 1.0
        if self.preset == "Fast" or not (self.detail.face_strength or self.detail.motion_strength):
            return None
        return self if self.enhanced else self.detail


class SeedVR2QualityProfile:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "preset": (list(PRESETS), {"default": "Quality",
                "tooltip": "Fast = v2.1. Balanced = v2.2. Quality adds adaptive restoration, tracking, "
                           "texture stabilization and scene detection. Crowd also tiles detection. "
                           "Maximum runs Crowd at full working resolution."}),
            "experimental_reference": ("BOOLEAN", {"default": False,
                "tooltip": "Quality, Crowd and Maximum only. Guide small faces from earlier, sharper "
                           "views in this shot. May change identity or expression. Inspect before sharing."}),
            "max_faces": ("INT", {"default": 0, "min": 0, "max": 32,
                "tooltip": "0 selects 4 in Balanced / Quality or 16 in Crowd / Maximum. "
                           "Higher limits take more time. To disable faces set face_strength to 0."}),
            "face_batch_size": ("INT", {"default": 4, "min": 1, "max": 8,
                "tooltip": "Simultaneous GFPGAN crops in enhanced modes. Reduce if short on VRAM."}),
            "face_strength": ("FLOAT", {"default": .80, "min": 0., "max": 1., "step": .05,
                "tooltip": "Maximum face blend. Reduce to retain more of the original likeness."}),
            "max_face_size": ("INT", {"default": 112, "min": 32, "max": 512, "step": 8,
                "tooltip": "Fade out face enhancement as the face approaches this width in source pixels."}),
            "motion_strength": ("FLOAT", {"default": .45, "min": 0., "max": 1., "step": .05,
                "tooltip": "Restore moving edges. Set to 0 to turn off the texture and motion pass."}),
            "temporal_strength": ("FLOAT", {"default": .35, "min": 0., "max": .8, "step": .05,
                "tooltip": "Share detail where neighboring frames agree. Set to 0 to stop temporal "
                           "blending. Experimental references have their own switch."}),
        }}

    RETURN_TYPES = ("SEEDVR2_PROFILE",)
    RETURN_NAMES = ("profile",)
    FUNCTION = "configure"
    CATEGORY = "SeedVR2/Long Video"

    def configure(self, preset, experimental_reference, max_faces, face_batch_size, face_strength,
                  max_face_size, motion_strength, temporal_strength):
        if preset not in PRESETS:
            raise ValueError(f"Unknown quality preset {preset!r}")
        count = max_faces or (16 if preset in ("Crowd", "Maximum") else 4)
        details = DetailSettings(face_strength, max_face_size, count, motion_strength, temporal_strength)
        reference = experimental_reference and preset in ("Quality", "Crowd", "Maximum") and face_strength > 0
        if experimental_reference and not reference:
            print("[SeedVR2 Long Video] Reference inactive. Use Quality, Crowd or Maximum with faces enabled.")
        return (Profile(preset, details, face_batch_size, reference),)


class SeedVR2FocusProfile(SeedVR2QualityProfile):
    """Keep the v2.3 node's saved widget order and behavior intact."""

    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        inputs["required"].update({
            "preserve_original_focus": ("BOOLEAN", {"default": True,
                "tooltip": "Quality, Crowd and Maximum only. Reduce restoration on out-of-focus "
                           "faces to keep the source's depth of field."}),
            "diagnostic_preview": ("BOOLEAN", {"default": False,
                "tooltip": "Quality, Crowd and Maximum with faces enabled. Show face diagnostics "
                           "on the restoration node. The saved video stays free of preview marks."}),
        })
        return inputs

    def configure(self, preset, experimental_reference, max_faces, face_batch_size, face_strength,
                  max_face_size, motion_strength, temporal_strength, preserve_original_focus=True,
                  diagnostic_preview=False):
        profile, = super().configure(preset, experimental_reference, max_faces, face_batch_size,
                                     face_strength, max_face_size, motion_strength, temporal_strength)
        if not profile.enhanced or not face_strength:
            return (profile,)
        return (replace(profile, preserve_original_focus=preserve_original_focus,
                        diagnostic_preview=diagnostic_preview),)


class EnhancedPass:
    """Retain only per-stream tracking, motion and scene state across VHS requeues."""
    def __init__(self, profile):
        from .scene import SceneDetector
        from .temporal import TemporalDetail
        from .crowd import CrowdFaces

        self.detail = profile.detail
        self.scene = SceneDetector()
        self.motion = TemporalDetail() if self.detail.motion_strength else None
        self.faces = CrowdFaces.create(profile) if self.detail.face_strength else None
        self.preview = None
        if self.faces and profile.diagnostic_preview:
            from .preview import FocusPreview
            self.preview = FocusPreview()
        print(f"[SeedVR2 Long Video] {profile.preset}, max faces {self.detail.max_faces}, "
              f"reference {'on' if profile.reference and self.faces else 'off'}.")

    def apply(self, source, restored):
        from comfy.model_management import throw_exception_if_processing_interrupted

        if len(source) != len(restored):
            raise ValueError("Detail refinement requires aligned source and output frames")
        if not self.faces and not self.motion:
            return restored
        if restored.untyped_storage().data_ptr() == source.untyped_storage().data_ptr():
            restored = restored.clone()
        count = references = cuts = 0
        for src, frame in zip(source, restored):
            throw_exception_if_processing_interrupted()
            original = src.detach().cpu().float().numpy()
            rgb = frame.detach().cpu().float().contiguous()
            cut = self.scene.update(original)
            cuts += int(cut)
            if self.motion:
                self.motion.frame(original, rgb.numpy(), self.detail.motion_strength,
                                  self.detail.temporal_strength, cut=cut)
            if self.faces:
                accepted, guided = self.faces.frame(original, rgb.numpy(), cut)
                count += accepted
                references += guided
                if self.preview:
                    self.preview.capture(original, self.faces.decisions, rgb.numpy())
            if rgb.data_ptr() != frame.data_ptr():
                frame.copy_(rgb)
        print(f"[SeedVR2 Long Video] Refined {count} faces in {len(source)} frames, "
              f"{references} reference assists, {cuts} scene cuts.")
        return restored
