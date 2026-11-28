"""Perception library: capture tools load without simulation or ML dependencies."""
__all__ = ["RoomEnv"]


def __getattr__(name):
    if name == "RoomEnv":
        from perception.env import RoomEnv
        return RoomEnv
    raise AttributeError(name)
