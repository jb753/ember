/* What the kernels need of the Fortran runtime, in a build for WebAssembly (see setup.py).
 *
 * Flang passes some arrays to its runtime by descriptor. Flang 22 writes the lengths in
 * one as 64-bit numbers whatever the target, but its runtime reads them as 32-bit ones if
 * built for wasm32, and stops the program. These functions read what the compiler writes,
 * and are all of the runtime that ember calls. A kernel that comes to need another leaves
 * it undefined, and the module then does not load.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    _Alignas(8) char *base;
    int64_t len; /* bytes in an element */
    int32_t version;
    int8_t rank, type, attribute, extra;
    struct {
        int64_t lower, n, step; /* step in bytes */
    } dim[];
} Desc;
_Static_assert(sizeof(Desc) == 24, "Not the layout that Flang writes");

#define VERSION 20240719 /* of the layout, which Flang writes in each */
#define MAX_RANK 15
#define ALLOCATABLE 2

static void check(const Desc *d)
{
    if (d->version != VERSION)
        abort();
}

static int64_t size(const Desc *d)
{
    int64_t n = 1;
    for (int i = 0; i < d->rank; i++)
        n *= d->dim[i].n;
    return n;
}

/* Copy all elements between arrays of the same shape. */
static void copy(const Desc *to, const Desc *from)
{
    int64_t at[MAX_RANK] = {0};
    for (int64_t left = size(from); left > 0; left--) {
        char *a = to->base, *b = from->base;
        for (int i = 0; i < from->rank; i++) {
            a += at[i] * to->dim[i].step;
            b += at[i] * from->dim[i].step;
        }
        memcpy(a, b, from->len);
        for (int i = 0; i < from->rank && ++at[i] == from->dim[i].n; i++)
            at[i] = 0;
    }
}

bool _FortranAIsContiguous(const Desc *d)
{
    int64_t step = d->len;
    check(d);
    if (size(d) == 0)
        return true;
    for (int i = 0; i < d->rank; i++) {
        if (d->dim[i].n != 1 && d->dim[i].step != step)
            return false;
        step *= d->dim[i].n;
    }
    return true;
}

/* Make `temp` a contiguous copy of `var`, for a call that needs one. */
void _FortranACopyInAssign(Desc *temp, const Desc *var, const char *file, int line)
{
    int64_t step = var->len;
    (void)file, (void)line;
    check(var);
    memcpy(temp, var, sizeof(Desc));
    temp->attribute = ALLOCATABLE;
    temp->extra = 0;
    for (int i = 0; i < var->rank; i++) {
        temp->dim[i].lower = 1;
        temp->dim[i].n = var->dim[i].n;
        temp->dim[i].step = step;
        step *= var->dim[i].n;
    }
    temp->base = malloc(step ? step : 1);
    if (!temp->base)
        abort();
    copy(temp, var);
}

/* After the call: copy `temp` back to `var`, null if it was only read, and free it. */
void _FortranACopyOutAssign(Desc *var, Desc *temp, const char *file, int line)
{
    (void)file, (void)line;
    if (var)
        copy(var, temp);
    free(temp->base);
    temp->base = NULL;
}

/* transfer() of one number to another of the same length, the only use of it in ember. */
void _FortranATransfer(Desc *out, const Desc *source, const Desc *mold, const char *file, int line)
{
    (void)file, (void)line;
    check(source);
    if (source->rank || mold->rank || source->len != mold->len)
        abort();
    out->base = malloc(source->len);
    if (!out->base)
        abort();
    memcpy(out->base, source->base, source->len);
}
