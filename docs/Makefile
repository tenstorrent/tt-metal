# Minimal makefile for Sphinx documentation
#

# You can set these variables from the command line, and also
# from the environment for the first two.
SPHINXOPTS    	?= -W
SPHINXBUILD   	?= sphinx-build
SOURCEDIR     	= source/$(REQUESTED_DOCS_PKG)
BUILDDIR      	= build
DOXYGENDIR    	= doxygen_build
HTMLDIR       	= $(BUILDDIR)/html
TT_METALIUM_BUILDDIR	= $(BUILDDIR)/tt-metalium
PORT          	?= 8888
DOCS_VERSION       	?= latest

GITHUB_TOKEN    ?= INSERT_TOKEN_HERE

# Put it first so that "make" without argument is like "make help".
help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

.PHONY: help default clean html publish build_doxygen sphinx_build_dir html/tt-metalium

default: html

all: clean html server

clean:
	@rm -rf $(BUILDDIR)
	@rm -rf $(DOXYGENDIR)

build_doxygen: clean
	@cd .. && doxygen docs/Doxyfile

sphinx_build_dir: clean
	@mkdir -p $(BUILDDIR)

html/tt-metalium: build_doxygen sphinx_build_dir
	@DOCS_VERSION=$(DOCS_VERSION) REQUESTED_DOCS_PKG=tt-metalium $(SPHINXBUILD) "$(SOURCEDIR)/tt-metalium" "$(TT_METALIUM_BUILDDIR)" $(SPHINXOPTS) $(O)

html: html/tt-metalium
	mkdir -p $(HTMLDIR)
	mv -f $(TT_METALIUM_BUILDDIR) $(HTMLDIR)/tt-metalium
	cp source/index.html $(HTMLDIR)/


server:
	@echo "Navigate to: \033[4;33mlocalhost:$(PORT)/index.html\033[0m"
	@cd $(HTMLDIR) && python -m http.server $(PORT)
