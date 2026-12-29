#include "mlxdlss_live.h"
#include <math.h>
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != 2) return 64;
    void *session = mlxdlss_live_create(argv[1], 1);
    if (!session) return 1;
    enum { width = 128, height = 128, pixels = width * height };
    static float rgb[3 * pixels], motion[2 * pixels], depth[pixels];
    static uint8_t protect[pixels];
    protect[0] = 255;
    int result = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < pixels * 3; ++j) rgb[j] = (j % 255) / 255.0f;
        result = mlxdlss_live_render(session, rgb, width, height, i, motion, depth, protect, i == 0, i, 1);
        if (result || rgb[1] != 1 / 255.0f) { result = 2; break; }
        for (int j = 0; j < pixels * 3; ++j) if (!isfinite(rgb[j])) result = 3;
        if (result) break;
        printf("Frame %d, first unprotected red value %.6f\n", i, rgb[3]);
    }
    mlxdlss_live_destroy(session);
    return result;
}
