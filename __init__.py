"""KDX Image Saver: images with metadata for Civitai and the ComfyUI workflow in one file."""

if __package__:  # loaded by ComfyUI as a package
    from .kdx_image_saver.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
else:  # imported as a plain module (pytest from the repo root)
    from kdx_image_saver.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
