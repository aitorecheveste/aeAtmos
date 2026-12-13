#!/bin/bash
exec /bin/bash "$(cd -- "$(dirname -- "$0")" && pwd -P)/installer/bootstrap.sh" "$@"
