"""Settings and training. Read ``arms``, then ``train``.

    config          all settings
    fault_config    the faults of training and testing
    arms            the controllers that are compared, and how each is built

    train           the training loop of one arm
    warm_start      starting from another arm
    collect         training episodes and the updates of one iteration
    es              how meta's actor learns after the warm-up
    heldout         the regular held-out checks and their score
    selection       keeping the best checkpoint
    early_stopping  when to stop
    logs, train_report, curves   JSON log, printed messages, figure

    tasks           plants and faults drawn for an episode
    rollouts        running episodes
    workers         running them in parallel processes
    metrics         violation burden, net production, statistics
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
