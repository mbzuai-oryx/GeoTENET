"""The detector of one model entry of the routing config, loaded in its detector process."""

from . import detection


def implementation(config):
    return detection


def load(config):
    return implementation(config).load(config)
