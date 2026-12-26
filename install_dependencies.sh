#!/bin/bash

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

set -e

usage()
{
    echo "Usage: sudo ./install_dependencies.sh [options]"
    echo
    echo "[--help, -h]                List this help"
    echo "[--validate, -v]            Validate that required packages are installed"
    echo "[--docker, -d]              Specialize execution for docker"
    echo "[--no-distributed]          Don't install distributed compute dependencies (OpenMPI)"
    echo "[--hugepages]               Install hugepages dependency"
    echo "[--sfpi]                    Install only SFPI package (minimal installation)"
    echo "[--source-only]             Loads functions into shell"
    exit 1
}

detect_os() {
    if [ -f /etc/os-release ]; then
        . /etc/os-release
        OS_ID="$ID"
        OS_VERSION="$VERSION_ID"
        OS_CODENAME="${UBUNTU_CODENAME:-$VERSION_CODENAME}"
        OS_ID_LIKE="$ID_LIKE"
    else
        echo "Error: /etc/os-release not found. Unsupported system."
        exit 1
    fi

    # Detect package manager
    for mgr in apt dnf yum; do
        if command -v "$mgr" >/dev/null 2>&1; then
            PKG_MANAGER="$mgr"
            break
        fi
    done
    if [ -z "$PKG_MANAGER" ]; then
        echo "Error: No supported package manager found"
        exit 1
    fi

    echo "Detected OS: $OS_ID $OS_VERSION ($PKG_MANAGER)"

    get_package_family
}

get_package_family() {
    case "$OS_ID" in
        ubuntu|debian)
            PKG_FAMILY="debian"
            ;;
        fedora|centos|rhel|rocky|almalinux)
            PKG_FAMILY="redhat"
            ;;
        *)
            # For distributions that are similar to supported ones
            if [[ "$OS_ID_LIKE" == *"debian"* ]] || [[ "$OS_ID_LIKE" == *"ubuntu"* ]]; then
                PKG_FAMILY="debian"
            elif [[ "$OS_ID_LIKE" == *"rhel"* ]] || [[ "$OS_ID_LIKE" == *"fedora"* ]]; then
                PKG_FAMILY="redhat"
            elif [[ "$PKG_MANAGER" == "apt" ]]; then
                # Debian derivatives that don't set ID_LIKE (e.g. openKylin)
                PKG_FAMILY="debian"
            elif [[ "$PKG_MANAGER" == "dnf" ]] || [[ "$PKG_MANAGER" == "yum" ]]; then
                PKG_FAMILY="redhat"
            else
                PKG_FAMILY="unknown"
            fi
            ;;
    esac
}

# Prebuilt toolchains (LLVM apt repo, Kitware CMake, SFPI, libc++-20) exist only for these hosts.
has_prebuilt_toolchains() {
    case "$(uname -m)" in
        x86_64|aarch64) return 0 ;;
        *) return 1 ;;
    esac
}

is_debian_based() {
    [[ "$PKG_FAMILY" == "debian" ]]
}

is_redhat_based() {
    [[ "$PKG_FAMILY" == "redhat" ]]
}

is_supported_os() {
    case "$OS_ID" in
        ubuntu|debian)
            return 0
            ;;
        fedora|centos|rhel|rocky|almalinux)
            return 0
            ;;
        *)
            if [[ "$OS_ID_LIKE" == *"debian"* ]] || [[ "$OS_ID_LIKE" == *"ubuntu"* ]]; then
                return 0
            elif [[ "$OS_ID_LIKE" == *"rhel"* ]] || [[ "$OS_ID_LIKE" == *"fedora"* ]]; then
                return 0
            elif [[ "$PKG_FAMILY" != "unknown" ]]; then
                return 0
            else
                return 1
            fi
            ;;
    esac
}

update_package_cache() {
    echo "[INFO] Updating package cache..."
    case "$PKG_MANAGER" in
        apt)
            apt-get update
            ;;
        dnf)
            dnf makecache
            ;;
        yum)
            yum makecache
            ;;
    esac
}

install_packages() {
    echo "[INFO] Installing packages: ${PACKAGES[*]}"
    case "$PKG_MANAGER" in
        apt)
            DEBIAN_FRONTEND="noninteractive" apt-get install -y --no-install-recommends "${PACKAGES[@]}"
            ;;
        dnf)
            dnf install -y "${PACKAGES[@]}"
            ;;
        yum)
            yum install -y "${PACKAGES[@]}"
            ;;
    esac
}

validate_packages() {
    echo "[INFO] Validating packages:"
    case "$PKG_MANAGER" in
        apt)
            dpkg-query -W -f='  ${Package} ${Status}\n' "${PACKAGES[@]}"
            echo "[INFO] Validation successful!"
            ;;
        dnf|yum)
            rpm -q --qf '  %{NAME} %{VERSION}-%{RELEASE}\n' "${PACKAGES[@]}"
            echo "[INFO] Validation successful!"
            ;;
    esac
}

cleanup_package_cache() {
    echo "[INFO] Cleaning up package cache..."
    case "$PKG_MANAGER" in
        apt)
            apt-get clean && rm -rf /var/lib/apt/lists/*
            ;;
        dnf)
            dnf clean all
            ;;
        yum)
            yum clean all
            ;;
    esac
}

# Initialize packages
init_packages() {
    # Check if package family is supported
    if [[ "$PKG_FAMILY" == "unknown" ]]; then
        echo "[ERROR] No package list available for $OS_ID (ID_LIKE: $OS_ID_LIKE) (PKG_FAMILY: $PKG_FAMILY)"
        exit 1
    fi

    # Set packages based on determined family
    case "$PKG_FAMILY" in
        debian)
            # Determine g++ version based on Ubuntu version
            local gpp_package="g++"
            case "$UBUNTU_CODENAME" in
                "jammy") # 22.04
                    gpp_package="g++-12"
                    echo "[INFO] Using g++-12 for Ubuntu 22.04 (gcc-12 will be installed as dependency)"
                    ;;
                "noble"|"resolute") # 24.04, 26.04 (26.04's default g++ is 15)
                    gpp_package="g++-14"
                    echo "[INFO] Using g++-14 for Ubuntu $OS_VERSION (gcc-14 will be installed as dependency)"
                    ;;
                *)
                    echo "[INFO] Using default g++ for $OS_ID $OS_VERSION"
                    ;;
            esac

            # All packages needed for TT-Metal development
            PACKAGES=(
                "git"
                "build-essential"
                "ninja-build"
                "pkg-config"
                "$gpp_package"
                "pandoc"
                "xz-utils"
                "openssl"
                "libssl-dev"
                "python3-dev"
                "python3-pip"
                "python3-venv"
                "python3-pkg-resources" # needed for setuptools
                "libhwloc-dev"
                "libnuma-dev"
                "libatomic1"
                "libstdc++6"
                "libtbb-dev"
                "libcapstone-dev"
                "wget"
                "curl"
                "xxd"
                "file" # SFPI dependency check
            )
            if has_prebuilt_toolchains; then
                PACKAGES+=("libc++-20-dev" "libc++abi-20-dev")
            else
                # No prebuilt SFPI for this host: sfpi-info.sh BUILD compiles the RISC-V
                # cross toolchain from source and needs the GCC build prerequisites.
                echo "[INFO] $(uname -m) host: SFPI will be built from source, adding GCC build prerequisites"
                PACKAGES+=(
                    "libgmp-dev"
                    "libmpc-dev"
                    "libmpfr-dev"
                    "libexpat1-dev"
                    "texinfo"
                    "flex"
                    "bison"
                    "gawk"
                    "autoconf"
                    "automake"
                    "patchutils"
                    "expect"
                    "mold"
                )
            fi
            # Add cmake to packages only if not in Docker (Docker provides via tool image)
            if [ "$docker" -ne 1 ]; then
                PACKAGES+=("cmake")
            fi
            if [ "$distributed" -eq 1 ]; then
                # gfortran: without it, libopenmpi-dev pulls in gfortran-16 on Ubuntu 26.04, and with it a GCC 16
                # installation without libstdc++-16-dev that clang then selects
                PACKAGES+=("gfortran" "openmpi-bin" "libopenmpi-dev")
            fi
            ;;
        redhat)
            PACKAGES=(
                "git"
                "gcc"
                "gcc-c++"
                "make"
                "llvm"
                "clang"
                "clang-tools-extra" # for linker-wrapper
                "cmake"
                "ninja-build"
                "openssl"
                "openssl-devel"
                "pkgconf-pkg-config"
                "xz"
                "python3-devel"
                "python3-pip"
                "hwloc-devel"
                "numactl-devel"
                "libatomic"
                "libstdc++"
                "intel-oneapi-tbb-devel"
                "capstone-devel"
                "wget"
                "curl"
                "vim-common" # Includes xxd
                "file" # SFPI dependency check
            )
            if [ "$distributed" -eq 1 ]; then
                PACKAGES+=("openmpi" "openmpi-devel")
            fi
            ;;
    esac
}

prep_system() {
    echo "[INFO] Preparing system for TT-Metal development ($OS_ID)..."

    case "$PKG_FAMILY" in
        debian)
            prep_ubuntu_system
            ;;
        redhat)
            prep_redhat_system
            ;;
        *)
            echo "[WARNING] No specific system preparation for $OS_ID"
            ;;
    esac
}

# Remove the LLVM apt sources this script has ever written; prep_ubuntu_system
# re-adds the ones that exist.
reset_llvm_apt_sources() {
    if ! is_debian_based; then
        return
    fi

    rm -f /etc/apt/sources.list.d/llvm-{17,20,23}.list /etc/apt/preferences.d/llvm-23
}

# Add the apt.llvm.org repo for one LLVM version if it is published for this
# release (it lags new releases). Returns 1 on a 404; any other probe failure
# exits, so a network error can't silently drop the LLVM packages.
add_llvm_apt_repo() {
    local version="$1"
    local keyring="$2"
    local url="https://apt.llvm.org/$OS_CODENAME/dists/llvm-toolchain-$OS_CODENAME-$version/Release"
    local probe # separate from the assignment so $? is wget's

    if probe="$(wget -S --spider --tries=3 --timeout=20 "$url" 2>&1)"; then
        echo "deb [signed-by=$keyring] https://apt.llvm.org/$OS_CODENAME/ llvm-toolchain-$OS_CODENAME-$version main" | tee "/etc/apt/sources.list.d/llvm-$version.list"
        return 0
    fi

    if echo "$probe" | grep -qE '404 Not Found|Remote file does not exist'; then
        echo "[INFO] apt.llvm.org has no LLVM $version repository for $OS_CODENAME; using the distro archive"
        return 1
    fi

    echo "[ERROR] Could not reach apt.llvm.org to check for LLVM $version ($OS_CODENAME):" >&2
    echo "$probe" >&2
    exit 1
}

prep_ubuntu_system() {
    echo "[INFO] Preparing Ubuntu/Debian system..."
    # Update package lists and install basic tools
    apt-get update
    apt-get install -y --no-install-recommends ca-certificates gpg lsb-release wget software-properties-common gnupg jq

    if ! has_prebuilt_toolchains; then
        echo "[INFO] $(uname -m) host: skipping LLVM apt repository and Kitware CMake download (using distro packages)"
        apt-get update
        return
    fi

    # Add LLVM repositories
    local llvm_keyring="/usr/share/keyrings/llvm-snapshot.gpg"
    local llvm_keyring_tmp
    llvm_keyring_tmp="$(mktemp "${llvm_keyring}.XXXXXX")"
    ( set -o pipefail; wget -O - https://apt.llvm.org/llvm-snapshot.gpg.key | gpg --dearmor --batch --yes --no-tty -o "$llvm_keyring_tmp" )
    chmod 0644 "$llvm_keyring_tmp"
    mv -f "$llvm_keyring_tmp" "$llvm_keyring"
    add_llvm_apt_repo 20 "$llvm_keyring" || true

    if add_llvm_apt_repo 23 "$llvm_keyring"; then
        # Without this, apt resolves shared package names (e.g. libc++1) to the
        # highest major version across repos, breaking libc++-20-dev ("held broken
        # packages"). Exact-name packages like clang-tidy-23 still install fine.
        cat <<EOF | tee /etc/apt/preferences.d/llvm-23
Package: *
Pin: release n=llvm-toolchain-$OS_CODENAME-23
Pin-Priority: 100
EOF
    fi

    # Install CMake from GitHub releases (skip in Docker, cmake provided via tool image)
    if [ "$docker" -ne 1 ]; then
        local cmake_version="4.0.2"
        local cmake_installer="/tmp/cmake-${cmake_version}-installer.sh"
        local cmake_arch="$(uname -m)"
        wget -q "https://github.com/Kitware/CMake/releases/download/v${cmake_version}/cmake-${cmake_version}-linux-${cmake_arch}.sh" -O "$cmake_installer"
        bash "$cmake_installer" --skip-license --prefix=/usr/local
        rm -f "$cmake_installer"
    else
        echo "[INFO] Skipping CMake install in Docker (cmake provided via tool image)"
    fi

    # Add GCC toolchain repository for specific g++ versions if needed
    case "$UBUNTU_CODENAME" in
        "noble")
            echo "[INFO] Adding toolchain repository for g++-14 on Ubuntu 24.04"
            add-apt-repository -y ppa:ubuntu-toolchain-r/test
            ;;
    esac

    apt-get update
}

prep_redhat_system() {
    echo "[INFO] Preparing Red Hat family system..."

    # Add Intel oneAPI repository for TBB 2021+
    # Legacy tbb-devel (2020.3) has an enum-out-of-range bug (oneapi-src/oneTBB#843)
    # that is rejected by clang when gcc-toolset-15's <execution> header pulls tbb/task.h
    cat > /etc/yum.repos.d/oneAPI.repo << 'REPO_EOF'
[oneAPI]
name=Intel oneAPI repository
baseurl=https://yum.repos.intel.com/oneapi
enabled=1
gpgcheck=1
repo_gpgcheck=1
gpgkey=https://yum.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB
# Keep the Intel repository scoped to the oneAPI TBB packages tt-metal needs.
# Without this, DNF may satisfy unrelated dependencies (for example OpenMPI)
# from oneAPI, pulling older Intel packages signed by keys not listed above.
includepkgs=intel-oneapi-tbb* intel-oneapi-common-* intel-oneapi-tcm-*
REPO_EOF
}

# Configure update-alternatives so gcc/g++ and clang/clang++ point to
# version-specific compilers. Only applies to Ubuntu (debian-based).
configure_compiler_alternatives() {
    if ! is_debian_based; then
        return
    fi

    if [[ "$OS_ID" != "ubuntu" ]]; then
        return
    fi

    case "$OS_VERSION" in
        22.04*)
            if [ -x /usr/bin/gcc-12 ]; then
                echo "[INFO] Setting gcc-12/g++-12 as defaults via update-alternatives"
                update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-12 120 || true
                update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-12 120 || true
                update-alternatives --set gcc /usr/bin/gcc-12 2>/dev/null || true
                update-alternatives --set g++ /usr/bin/g++-12 2>/dev/null || true
            fi
            ;;
        24.04*|26.04*)
            if [ -x /usr/bin/gcc-14 ]; then
                echo "[INFO] Setting gcc-14/g++-14 as defaults via update-alternatives"
                update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-14 140 || true
                update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-14 140 || true
                update-alternatives --set gcc /usr/bin/gcc-14 2>/dev/null || true
                update-alternatives --set g++ /usr/bin/g++-14 2>/dev/null || true
            fi
            ;;
        *)
            echo "[INFO] No GCC/G++ version override for Ubuntu $OS_VERSION"
            ;;
    esac

    # Set llvm-20 toolchain as default when installed
    if [ -x /usr/bin/clang-20 ]; then
        echo "[INFO] Setting llvm-20 toolchain as defaults via update-alternatives"
        for tool in clang clang++; do
            update-alternatives --install /usr/bin/$tool $tool /usr/bin/${tool}-20 100 || true
            update-alternatives --set $tool /usr/bin/${tool}-20 2>/dev/null || true
        done
    fi
}

# clang-tidy defaults to v23, falling back to v20. Runs for docker and bare-metal.
configure_clang_tidy_alternatives() {
    if ! is_debian_based; then
        return
    fi

    local version
    for version in 23 20; do
        if [ -x /usr/bin/clang-tidy-$version ]; then
            echo "[INFO] Setting clang-tidy-$version as default via update-alternatives"
            update-alternatives --install /usr/bin/clang-tidy clang-tidy /usr/bin/clang-tidy-$version 100 || true
            update-alternatives --set clang-tidy /usr/bin/clang-tidy-$version 2>/dev/null || true
            return
        fi
    done
}

# We currently have an affinity to clang as it is more thoroughly tested in CI
# However g++-12 and later should also work

install_llvm() {
    # Only install LLVM on debian-based systems
    if ! is_debian_based; then
        echo "[WARNING] Skipping LLVM installation for non-debian distribution ($OS_ID)"
        return
    fi

    if ! has_prebuilt_toolchains; then
        echo "[INFO] Skipping LLVM installation on $(uname -m) (no apt.llvm.org packages; build_metal.sh uses GCC here)"
        return
    fi

    # Install LLVM 20:
    # - clang-20: default toolchain for tt-metal (build_metal.sh) and tt-train
    echo "[INFO] Checking if LLVM 20 is already installed..."
    if command -v clang-20 &> /dev/null; then
        echo "[INFO] LLVM 20 is already installed. Skipping installation."
    else
        echo "[INFO] Installing LLVM 20..."
        apt-get install -y clang-20 lldb-20 lld-20 clangd-20
    fi

    # clang-tidy-23 only, not the full llvm-23 toolchain.
    echo "[INFO] Checking if clang-tidy-23 is already installed..."
    if command -v clang-tidy-23 &> /dev/null; then
        echo "[INFO] clang-tidy-23 is already installed. Skipping installation."
    elif apt-cache show clang-tidy-23 > /dev/null 2>&1; then
        echo "[INFO] Installing clang-tidy-23..."
        apt-get install -y --no-install-recommends clang-tidy-23
    elif [ "$docker" -eq 1 ]; then
        echo "[ERROR] clang-tidy-23 is not available for $OS_ID $OS_VERSION ($OS_CODENAME)." >&2
        exit 1
    else
        echo "[WARNING] clang-tidy-23 is not available for $OS_ID $OS_VERSION ($OS_CODENAME); skipping."
    fi
}

install_sfpi() {

    local version_file=$(dirname $0)/tt_metal/sfpi-info.sh
    if ! [[ -r $version_file ]] ; then
	version_file=$(dirname $0)/sfpi-info.sh
	if ! [[ -r $version_file ]] ; then
	    echo "[ERROR] sfpi-info.sh not found" >&2
	    exit 1
	fi
    fi
    eval local $($version_file SHELL)
    if [[ -z $sfpi_hash ]] && ! has_prebuilt_toolchains; then
	echo "[INFO] No prebuilt SFPI for $sfpi_arch $sfpi_dist; it will be built from source at configure time (tt_metal/sfpi-info.sh BUILD)"
	return
    fi
    if [[ -z $sfpi_pkg ]] ; then
        echo "[ERROR] Unknown packaging system for $sfpi_dist" >&2
        exit 1
    fi
    if [[ -z $sfpi_hash ]] ; then
	echo "[ERROR] SFPI $sfpi_version $sfpi_pkg package for $sfpi_arch $sfpi_dist is not available" >&2
	exit 1
    fi
    local TEMP_DIR=$(mktemp -d)
    wget -P $TEMP_DIR "$sfpi_url/$sfpi_filename"
    if [[ $(${sfpi_hashtype}sum -b "${TEMP_DIR}/$sfpi_filename" | cut -d' ' -f1) \
	     != "$sfpi_hash" ]] ; then
	echo "[ERROR] SFPI $sfpi_filename ${sfpi_hashtype} mismatch" >&2
	if [[ -d $TEMP_DIR ]] ; then
	    rm -rf $TEMP_DIR
	fi
	exit 1
    fi
    # we must select exactly this version
    case "$sfpi_pkg" in
	deb)
	    apt-get install -y --allow-downgrades $TEMP_DIR/$sfpi_filename
	    ;;
	rpm)
	    rpm --upgrade --force $TEMP_DIR/$sfpi_filename
	    ;;
	*)
	    echo "[ERROR] Unknown packaging system $sfpi_pkg" >&2
	    if [[ -d $TEMP_DIR ]] ; then
		rm -rf $TEMP_DIR
	    fi
	    exit 1
	    ;;
    esac
    if [[ -d $TEMP_DIR ]] ; then
	rm -rf $TEMP_DIR
    fi
    sfpi_installed=1
}

install_mpi_ulfm() {
    # Only install if distributed flag is set
    if [ "$distributed" -ne 1 ]; then
        echo "[INFO] Skipping MPI ULFM installation (distributed mode not enabled)"
        return
    fi

    # Check if OS is Ubuntu/Debian-based
    if ! is_debian_based; then
        echo "[WARNING] MPI ULFM installation is currently only supported on Ubuntu/Debian-based distributions"
        echo "[WARNING] This function needs to be expanded to support $OS_ID"
        return
    fi

    # Only install MPI ULFM for Ubuntu 24.04 or older
    local VERSION_NUM=$(echo "$OS_VERSION" | sed 's/\.//')

    if [[ "$OS_ID" == "ubuntu" ]] && [ "$VERSION_NUM" -gt "2404" ]; then
        echo "[INFO] Skipping MPI ULFM installation for Ubuntu $OS_VERSION (only needed for 24.04 or older)"
        return
    fi

    local DEB_ARCH="$(uname -m)"
    if [[ "$DEB_ARCH" != "x86_64" ]]; then
        echo "[INFO] Skipping MPI ULFM installation on $DEB_ARCH (only amd64 package is available)"
        return
    fi

    DEB_URL="https://github.com/tenstorrent/ompi/releases/download/v5.0.7/openmpi-ulfm_5.0.7-1_amd64.deb"
    DEB_FILE="$(basename "$DEB_URL")"

    # 1. Create temp workspace
    TMP_DIR="$(mktemp -d)"
    cleanup_mpi_temp() { rm -rf "$TMP_DIR"; }
    trap cleanup_mpi_temp EXIT INT TERM

    echo "[INFO] Downloading $DEB_FILE …"
    wget -q --show-progress -O "$TMP_DIR/$DEB_FILE" "$DEB_URL"

    # 2. Install
    echo "[INFO] Installing $DEB_FILE …"
    apt-get update -qq
    apt-get install -f -y "$TMP_DIR/$DEB_FILE"
}

# We don't really want to have hugepages dependency
# This could be removed in the future

configure_hugepages() {
    # Check if OS is Ubuntu/Debian-based
    if ! is_debian_based; then
        echo "[WARNING] Hugepages configuration is currently only supported on Ubuntu/Debian-based distributions"
        echo "[WARNING] This function needs to be expanded to support $OS_ID"
        return
    fi

    # Fetch the latest tt-tools release link and name of package
    TT_TOOLS_LINK=$(wget -qO- https://api.github.com/repos/tenstorrent/tt-system-tools/releases/latest | jq -r '.assets[] | select(.name | endswith(".deb")) | .browser_download_url')
    TT_TOOLS_NAME=$(wget -qO- https://api.github.com/repos/tenstorrent/tt-system-tools/releases/latest | jq -r '.assets[] | select(.name | endswith(".deb")) | .name')

    echo "[INFO] Installing Tenstorrent Hugepages Service $TT_TOOLS_NAME..."
    TEMP_DIR=$(mktemp -d)
    wget -P $TEMP_DIR $TT_TOOLS_LINK
    apt-get install -y --no-install-recommends $TEMP_DIR/$TT_TOOLS_NAME
    sudo systemctl enable --now 'dev-hugepages\x2d1G.mount'
    sudo systemctl enable --now tenstorrent-hugepages.service
    rm -rf "$TEMP_DIR"
}

install() {
    echo "[INFO] Installing TT-Metalium dependencies for $OS_ID ($PKG_MANAGER)..."

    # Before the first update: a stale llvm-*.list can make it exit 100.
    reset_llvm_apt_sources

    # Update package cache first
    update_package_cache

    # Prepare system (repositories, keys, etc.)
    prep_system

    # Install core packages
    install_packages

    # Install specialized components (SFPI and MPI/ULFM come from container layers when --docker)
    if [ "$docker" -ne 1 ]; then
        install_sfpi
        install_mpi_ulfm
    fi
    install_llvm

    # Set gcc/g++ and clang/clang++ defaults via update-alternatives (docker builds only)
    if [ "$docker" -eq 1 ]; then
        configure_compiler_alternatives
    fi
    configure_clang_tidy_alternatives

    # Configure system (hugepages, etc.) - only for baremetal if requested (not docker)
    if [ "$docker" -ne 1 ] && [ "$hugepages" -eq 1 ]; then
        configure_hugepages
    fi
}

cleanup() {
    if [ "$docker" -eq 1 ]; then
        cleanup_package_cache
    fi
}

main() {
    # Alright, lets run some things!

    if [ "$EUID" -ne 0 ]; then
        echo "This script must be run as root. Please use sudo."
        usage
    fi

    VERSION=`grep '^VERSION_ID=' /etc/os-release | awk -F= '{print $2}' | tr -d '"'`

    # Initialize OS detection and validation
    detect_os

    if ! is_supported_os; then
        echo "Error: $OS_ID is not currently supported."
        echo "Supported distributions: Ubuntu, Debian, Fedora, CentOS, RHEL, Rocky Linux, AlmaLinux"
        exit 1
    fi

    validate=0
    docker=0
    sfpi_installed=0
    distributed=1
    hugepages=0
    sfpi_only=0

    while [ $# -gt 0 ]; do
        case "$1" in
            --help|-h)
                usage
                ;;
            --validate|-v)
                validate=1
                shift
                ;;
            --docker|-d)
                docker=1
                shift
                ;;
            --no-distributed)
                distributed=0
                shift
                ;;
            --hugepages)
                hugepages=1
                shift
                ;;
            --sfpi)
                sfpi_only=1
                shift
                ;;
            *)
                echo "Unknown option: $1"
                usage
                ;;
        esac
    done

    init_packages

    if [ "$sfpi_only" -eq 1 ]; then
        install_sfpi
        if [ "$sfpi_installed" -eq 1 ]; then
            echo "[INFO] SFPI installation completed successfully!"
        else
            echo "[INFO] SFPI was not installed; build_metal.sh will build it from source at configure time."
        fi
    elif [ "$validate" -eq 1 ]; then
        validate_packages
    else
        install
        echo "[INFO] TT-Metalium dependencies installed successfully!"
    fi

    cleanup

}

if [ "${1}" != "--source-only" ]; then
    main "${@}"
fi
