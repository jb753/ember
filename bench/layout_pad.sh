# Sourced by the bench drivers. `layout_pad` prints a random-length run of
# filler (0..4080 bytes, in 16-byte steps) for the drivers to export as
# EMBER_LAYOUT_PAD on every rank they launch.
#
# WHY. A process's memory layout -- the stack's starting address, and with it
# where the interpreter's and the kernels' working data fall relative to one
# another modulo the page -- is a deterministic function of its argv and
# environment. Launching the same command line every time therefore redraws
# NOTHING: every "replicated" launch lands in the same layout. Measured on the
# IRS smoother at 86k cells, the identical build ran at ~905, ~970 or
# ~1000 us/call depending only on the environment's size, and eight launches
# of a cross-build A/B all agreed on a +6.9% that was pure layout luck (with
# the padding randomised, the same comparison came out at -1.0%). Padding the
# environment by a random amount per rank per launch makes each launch a real
# draw, which is what Rule 11 (replicate at the launch) assumes.
#
# Set LAYOUT_PAD=0 to turn it off, e.g. to reproduce one fixed layout.
layout_pad() {
    [ "${LAYOUT_PAD:-1}" = 0 ] && return 0
    head -c $(( (RANDOM % 256) * 16 )) /dev/zero | tr '\0' x
}
