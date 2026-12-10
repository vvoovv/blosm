# Protocol Buffers - Google's data interchange format
# Copyright 2008 Google Inc.  All rights reserved.
#
# Use of this source code is governed by a BSD-style
# license that can be found in the LICENSE file or at
# https://developers.google.com/open-source/licenses/bsd
"""Determine which implementation of the protobuf API is used in this process."""

# Blosm ships only the Python runtime, private to this addon.
_c_module = None

def Type():
  return 'python'

def IsPythonDefaultSerializationDeterministic():
  return False
