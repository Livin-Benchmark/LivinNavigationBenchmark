"""Lifecycle of simulator recording cameras."""

def destroy_recording_camera(camera):
    if camera is None:
        return
    try:
        camera.pause()
        camera._stage_open_callback = camera._timer_reset_callback = None
        if getattr(camera, "_fabric_time_annotator", None) is not None:
            camera._fabric_time_annotator.detach([camera.get_render_product_path()])
    except Exception as cleanup_error:
        try:
            camera.destroy()
        except Exception as destroy_error:
            cleanup_error.add_note(f"Camera destruction also failed: {destroy_error}")
        raise
    camera.destroy()
