/*
 * Copyright (c) 2017 Rob Clark <rclark@redhat.com>
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sub license,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the
 * next paragraph) shall be included in all copies or substantial portions
 * of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

#ifndef _DRM_COMMON_H
#define _DRM_COMMON_H

#include <xf86drm.h>
#include <xf86drmMode.h>

struct plane {
	drmModePlane *plane;
	drmModeObjectProperties *props;
	drmModePropertyRes **props_info;
	uint32_t num_formats;
	uint32_t *formats;
	uint32_t num_modifiers;
	uint64_t *modifiers;
};

struct crtc {
	drmModeCrtc *crtc;
	drmModeObjectProperties *props;
	drmModePropertyRes **props_info;
};

struct connector {
	drmModeConnector *connector;
	drmModeObjectProperties *props;
	drmModePropertyRes **props_info;
};

struct drm {
	int fd;

	struct plane *plane;
	struct crtc *crtc;
	struct connector *connector;
	int crtc_index;

	drmModeModeInfo *mode;
	uint32_t crtc_id;
	uint32_t connector_id;

	bool async_page_flip;

	// Whether stdin is watched for a request to stop the render loops, as
	// decided once by init_drm(), see drm_user_interrupted()
	bool watch_stdin;

	// Number of frames to run for
	unsigned int frames;

	int (*run)(const struct gbm *gbm, const struct egl *egl, int (u_int64_t start_time, uint frame));
};

struct drm_fb {
	struct gbm_bo *bo;
	uint32_t fb_id;
};

struct drm_fb * drm_fb_get_from_bo(struct gbm_bo *bo);

/* Requests the render loops to stop, and tells whether it was requested. A
 * loop then ends before its next frame, and stops waiting for a page flip
 * that does not come, see drm_wait_flip(). Once it has seen the request, it
 * sets no mode and queues no page flip any more: the caller of stop() may
 * have given up waiting for it, and restored the mode. A mode set or a page
 * flip that it was already making still goes through. The request can be
 * made at any time, from any thread, and is never reset. */
void drm_stop(void);
bool drm_stopped(void);

/* Whether the user asked to stop the render loops through stdin, i.e. whether
 * stdin, when it is watched, can be read from. It does not block.
 *
 * stdin is watched when a request to stop can come from it, which init_drm()
 * decides once:
 * - a terminal: a line or Ctrl-D typed on it (any key, when it is not in line
 *   mode), or its hang-up, stops the loops;
 * - a pipe or a socket whose other end is open when init_drm() runs, e.g.,
 *   that of an SSH session without a terminal: input, or the other end being
 *   closed, stops the loops.
 * Anything else is not watched: /dev/null, a file, a terminal that has
 * already hung up, and a pipe or a socket whose other end is already closed
 * can always be read from, which is no request to stop, and no request to
 * stop is expected from any other kind of stdin.
 *
 * The legacy loop with asynchronous page flips never looks at stdin. */
bool drm_user_interrupted(const struct drm *drm);

/* Block until the pending page flip event has been handled, i.e. until
 * *waiting_for_flip is cleared by the page flip handler.
 * Returns 0 once the flip completed, and a negative value on error. Returns
 * 1 when the loop has to end with the flip still pending: the user asked to
 * stop (see drm_user_interrupted()), or a stop is requested (see drm_stop())
 * and a whole 0.1 s step of the wait has passed without the flip. */
int drm_wait_flip(const struct drm *drm, int *waiting_for_flip, drmEventContext *evctx);

/* Whether the triple-buffered render loop is requested, and usable with
 * the other options. Prints why it is not used otherwise. */
bool drm_triple_buffer(const struct options *options);

/* Queue a vblank-synced page flip to the framebuffer fb_id. The
 * completion event of the flip must carry user_data. modeset is set as
 * long as nothing has been put on scan-out, in which case the flip must
 * also set the mode. Returns 0 on success. */
typedef int (*drm_queue_flip_fn)(uint32_t fb_id, bool modeset, void *user_data);

/*
 * Triple-buffered render loop. The default loops wait for each page flip
 * to complete, that is for the next vblank, before they render the next
 * frame. A frame that takes slightly longer than a refresh interval then
 * misses a vblank and waits for the following one, so the frame rate
 * drops to the next divisor of the refresh rate, e.g., from 60 to 30 fps.
 *
 * This loop renders the next frame while the flip is pending instead,
 * and only waits for the flip right before it queues the next one: the
 * kernel refuses a page flip, or a nonblocking atomic commit, with EBUSY
 * while another one is pending. Flips remain synchronized to vblank, so
 * there is no tearing, and at most one is pending at any time.
 *
 * Three buffers of the GBM surface are then in use at the same time: the
 * one on scan-out, the one the pending flip moves scan-out to, and the
 * one being rendered into. The first two are locked, the third one never
 * is before the pending flip has completed. The surface must provide
 * that third buffer.
 *
 * The cost is latency, up to one refresh interval more than with the
 * default loops: a frame that renders faster than the refresh rate is
 * displayed two refresh intervals after its rendering started, instead
 * of one, and a slower one at the first vblank after it is ready,
 * instead of its render time rounded up to a whole number of intervals.
 *
 * bo is the buffer that is already on scan-out, or NULL when the first
 * flip is to set the mode.
 */
int drm_run_triple(const struct drm *drm, const struct gbm *gbm, const struct egl *egl,
                   int (*render)(uint64_t start_time, uint frame),
                   struct gbm_bo *bo, drm_queue_flip_fn queue_flip);

int find_drm_device();

int find_plane_prop(const struct drm *drm, const char *name, unsigned int *prop_idx);

const uint64_t *get_drm_format_modifiers(const struct drm *drm, unsigned int *count);

int init_drm(struct drm *drm, int fd, const struct options *options);

const struct drm *init_drm_legacy(int fd, const struct options *options);

const struct drm *init_drm_atomic(int fd, const struct options *options);

#endif /* _DRM_COMMON_H */
