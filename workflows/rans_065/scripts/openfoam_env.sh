#!/usr/bin/env bash

# Prefer an already-sourced OpenFOAM environment. Otherwise source the explicit
# bashrc supplied by the caller. No machine-specific installation path is
# embedded in the publication tree.
if command -v rhoCentralFoam >/dev/null 2>&1 && \
   command -v foamDictionary >/dev/null 2>&1; then
    return 0 2>/dev/null || exit 0
fi

openfoam_bashrc="${OPENFOAM_BASHRC:-${C608_OPENFOAM_BASHRC:-}}"
if [[ -z "$openfoam_bashrc" && -n "${WM_PROJECT_DIR:-}" ]]; then
    openfoam_bashrc="$WM_PROJECT_DIR/etc/bashrc"
fi

if [[ -z "$openfoam_bashrc" || ! -f "$openfoam_bashrc" ]]; then
    echo "OpenFOAM is not sourced. Set OPENFOAM_BASHRC or C608_OPENFOAM_BASHRC." >&2
    return 2 2>/dev/null || exit 2
fi

# shellcheck disable=SC1090
source "$openfoam_bashrc"

if ! command -v rhoCentralFoam >/dev/null 2>&1; then
    echo "rhoCentralFoam is unavailable after sourcing $openfoam_bashrc" >&2
    return 2 2>/dev/null || exit 2
fi
