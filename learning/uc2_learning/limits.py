"""Navigation command limits in m/s and rad/s."""

MAX_VEL_X = 0.35
MIN_VEL_X = -0.05
MAX_VEL_THETA = 0.70

VELOCITY_LIMITS = dict(max_vel_x=MAX_VEL_X, min_vel_x=MIN_VEL_X, max_vel_theta=MAX_VEL_THETA)
# Jobs saved before limits were recorded used this action scaling.
LEGACY_VELOCITY_LIMITS = dict(max_vel_x=0.20, min_vel_x=-0.05, max_vel_theta=0.50)
