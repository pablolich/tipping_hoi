# Numerical settings, read from settings.toml (or from the file named in the environment variable SETTINGS_FILE).

using TOML

const SETTINGS_FILE = get(ENV, "SETTINGS_FILE", joinpath(@__DIR__, "..", "settings.toml"))
const SETTINGS = TOML.parsefile(SETTINGS_FILE)

const N_DIRECTIONS    = Int(SETTINGS["scan"]["directions"])
const LARGEST_STRESS  = Float64(SETTINGS["scan"]["largest_stress"])
const ZERO_ABUNDANCE  = Float64(SETTINGS["scan"]["zero_abundance"])
const LAMBDA_TOL      = Float64(SETTINGS["scan"]["eigenvalue_zero"])
const MAX_STEPS_PT    = Int(SETTINGS["scan"]["tracker_steps"])
const STATE_BEFORE    = Float64(SETTINGS["scan"]["state_before"])
const ALPHA_GRID      = Float64.(SETTINGS["scan"]["alphas"])

const LINEAR_CHECKS     = Int(SETTINGS["scan"]["linear"]["stability_checks"])
const LINEAR_BISECTIONS = Int(SETTINGS["scan"]["linear"]["bisections"])

const REL_ERR    = Float64(SETTINGS["integrate"]["relative_error"])
const ABS_ERR    = Float64(SETTINGS["integrate"]["absolute_error"])
const LONGEST    = Float64(SETTINGS["integrate"]["longest"])
const STOP_BELOW = Float64(SETTINGS["integrate"]["stop_below"])
const SETTLED    = Float64(SETTINGS["integrate"]["settled"])
const NEWTON_DISTANCE = Float64(SETTINGS["integrate"]["newton_distance"])

const ABSENT_BELOW  = Float64(SETTINGS["species"]["absent_below"])
const INVADES_ABOVE = Float64(SETTINGS["species"]["invades_above"])
const RELEASE        = Float64(SETTINGS["after_fold"]["release"])
const RETURN_SECONDS = Float64(SETTINGS["after_fold"]["return_seconds"])

const ALPHA_EFF_POINTS        = Int(SETTINGS["alpha_eff"]["points"])
const ALPHA_EFF_CONCENTRATION = Float64(SETTINGS["alpha_eff"]["concentration"])
const ALPHA_EFF_SEED          = Int(SETTINGS["alpha_eff"]["seed"])
