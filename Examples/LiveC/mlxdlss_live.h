#ifndef MLXDLSS_LIVE_H
#define MLXDLSS_LIVE_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Synchronous. Serialize calls on a host worker. Release the handle once.
   All arrays are contiguous, interleaved, row-major, at the same extent.
   rgb is in/out float32 RGB in [0,1]. Pass current-to-previous UV pairs
   and one depth per pixel, or NULL for both to estimate motion.
   protect is optional. 255 restores the source pixel, 0 keeps the effect.
   Styles 0..3 select standard, natural, cinematic, neutral. Intensity 0..2.
   Returns 0 on success, 1 for invalid input, 2 if rendering failed. */
void *mlxdlss_live_create(const char *package_path, int32_t reversed_depth);
int32_t mlxdlss_live_render(void *session, float *rgb, int32_t width, int32_t height,
                            uint64_t frame_index, const float *motion_uv, const float *depth,
                            const uint8_t *protect, int32_t reset, int32_t style, float intensity);
void mlxdlss_live_destroy(void *session);

#ifdef __cplusplus
}
#endif
#endif
