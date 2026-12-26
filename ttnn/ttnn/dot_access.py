# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from typing import Union


def dot_access_getattr(dictionary: dict, name: str):
    # __getattr__ has to raise AttributeError: hasattr, getattr with a default and copy.deepcopy rely on it.
    try:
        return dict.__getitem__(dictionary, name)
    except KeyError:
        raise AttributeError(f"'{type(dictionary).__name__}' object has no attribute '{name}'") from None


def dot_access_delattr(dictionary: dict, name: str) -> None:
    try:
        dict.__delitem__(dictionary, name)
    except KeyError:
        raise AttributeError(f"'{type(dictionary).__name__}' object has no attribute '{name}'") from None


class DotAccessDict(dict):
    __getattr__ = dot_access_getattr
    __delattr__ = dot_access_delattr


def make_dot_access_dict(dictionary: Union[dict, DotAccessDict], *, ignore_types=None) -> DotAccessDict:
    if isinstance(dictionary, DotAccessDict):
        return dictionary
    elif ignore_types is not None and isinstance(dictionary, ignore_types):
        return dictionary
    preprocessed_dictionary = {}
    for key, value in dictionary.items():
        if isinstance(value, dict):
            value = make_dot_access_dict(value, ignore_types=ignore_types)
        preprocessed_dictionary[key] = value
    return DotAccessDict(preprocessed_dictionary)
