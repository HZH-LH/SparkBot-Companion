#include <assert.h>
#include "companion_backchannel.h"

int main(void) {
    assert(companion_is_ambiguous_filler("嗯"));
    assert(companion_is_ambiguous_filler(" 嗯。\n"));
    assert(companion_is_ambiguous_filler("嗯."));
    assert(!companion_is_ambiguous_filler("嗯，我想去公园。"));
    assert(!companion_is_ambiguous_filler("嗯嗯"));
    assert(!companion_is_ambiguous_filler("嗯？"));
    assert(!companion_is_ambiguous_filler("你好"));
    assert(!companion_is_ambiguous_filler(NULL));
    return 0;
}
