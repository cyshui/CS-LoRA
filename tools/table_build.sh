#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
OUTPUT_DIR="$PROJECT_ROOT/tables"
RESULT_ROOT="$PROJECT_ROOT/result"

mkdir -p "$OUTPUT_DIR"

MERGED_FILE="$OUTPUT_DIR/result_table.md"
> "$MERGED_FILE"

for method_dir in "$RESULT_ROOT"/*/; do
    [ -d "$method_dir" ] || continue
    method_name="$(basename "$method_dir")"
    echo "=== Building table for: $method_name ==="
    python "$SCRIPT_DIR/build_result_table.py" \
        --result-dir "$method_dir" \
        --output "$OUTPUT_DIR/${method_name}_table.md" "$@"
    printf "\n# %s\n\n" "$method_name" >> "$MERGED_FILE"
    cat "$OUTPUT_DIR/${method_name}_table.md" >> "$MERGED_FILE"
    printf "\n" >> "$MERGED_FILE"
done

echo "Result tables saved to: $OUTPUT_DIR/"
echo "Merged table: $MERGED_FILE"
