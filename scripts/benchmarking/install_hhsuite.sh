#!/bin/bash
# Install hhsuite system-wide in ~/hhsuite
# Automatically detects architecture and builds from source if needed

set -e

INSTALL_DIR="$HOME/hhsuite"
TMP_DIR=$(mktemp -d)
ARCH=$(uname -m)

echo "Installing hhsuite to $INSTALL_DIR"
echo "Detected architecture: $ARCH"

cleanup() {
    echo "Cleaning up temporary files..."
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

# Function to add hhsuite to bashrc
add_to_bashrc() {
    EXPORT_LINE="export PATH=\"\$PATH:$INSTALL_DIR/bin:$INSTALL_DIR/scripts\""
    BASHRC="$HOME/.bashrc"

    if [ -f "$BASHRC" ]; then
        if grep -qF "hhsuite/bin" "$BASHRC"; then
            echo "PATH already configured in $BASHRC"
        else
            echo "" >> "$BASHRC"
            echo "# hhsuite (added by install_hhsuite.sh)" >> "$BASHRC"
            echo "$EXPORT_LINE" >> "$BASHRC"
            echo "Added hhsuite to PATH in $BASHRC"
        fi
    else
        echo "# hhsuite (added by install_hhsuite.sh)" > "$BASHRC"
        echo "$EXPORT_LINE" >> "$BASHRC"
        echo "Created $BASHRC with hhsuite PATH"
    fi

    export PATH="$PATH:$INSTALL_DIR/bin:$INSTALL_DIR/scripts"
}

# Check if already installed
if [ -x "$INSTALL_DIR/bin/hhfilter" ]; then
    echo "hhsuite already installed at $INSTALL_DIR"
    add_to_bashrc
    echo ""
    echo "Run 'source ~/.bashrc' or open a new terminal to use hhfilter."
    echo "To reinstall, first remove: rm -rf $INSTALL_DIR"
    exit 0
fi

# Try precompiled binary for x86_64
if [ "$ARCH" = "x86_64" ]; then
    echo "Downloading precompiled binary for x86_64..."
    mkdir -p "$INSTALL_DIR"
    curl -fsSL https://github.com/soedinglab/hh-suite/releases/download/v3.3.0/hhsuite-3.3.0-SSE2-Linux.tar.gz | tar xz -C "$INSTALL_DIR" --strip-components=0

    # Test if binary works
    if "$INSTALL_DIR/bin/hhfilter" 2>&1 | grep -q "HHfilter"; then
        echo "Precompiled binary works!"
    else
        echo "Precompiled binary failed, building from source..."
        rm -rf "$INSTALL_DIR"
        ARCH="build_from_source"
    fi
fi

# Build from source for non-x86_64 or if precompiled failed
if [ "$ARCH" != "x86_64" ]; then
    echo "Building hhsuite from source..."

    # Check dependencies
    if ! command -v cmake &> /dev/null; then
        echo "ERROR: cmake is required but not installed."
        exit 1
    fi
    if ! command -v make &> /dev/null; then
        echo "ERROR: make is required but not installed."
        exit 1
    fi
    if ! command -v g++ &> /dev/null; then
        echo "ERROR: g++ is required but not installed."
        exit 1
    fi

    # Clone source
    echo "Cloning hhsuite source..."
    git clone --depth 1 https://github.com/soedinglab/hh-suite.git "$TMP_DIR/hh-suite"

    # Build
    echo "Configuring build..."
    mkdir -p "$TMP_DIR/hh-suite/build"
    cd "$TMP_DIR/hh-suite/build"
    cmake -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR" .. > /dev/null

    echo "Compiling (this may take a few minutes)..."
    make -j$(nproc) > /dev/null 2>&1

    echo "Installing..."
    make install > /dev/null
fi

# Verify installation
if [ -x "$INSTALL_DIR/bin/hhfilter" ]; then
    echo ""
    echo "============================================"
    echo "hhsuite installed successfully!"
    echo "============================================"
    echo ""
    add_to_bashrc
    echo ""
    echo "Run 'source ~/.bashrc' or open a new terminal to use hhfilter."
    echo ""
else
    echo "ERROR: Installation failed!"
    exit 1
fi
