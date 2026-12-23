"""운영 재학습 지점과 등록 대상."""

TRAINING_TARGETS = {
    "l3_entry": ("bosch_l3_entry_training", "bosch-l3-risk", 723),
    "l3_mid": ("bosch_l3_mid_training", "bosch-l3-mid-risk", 968),
}
MODEL_NAMES = ("histgb", "random_forest")
