from typing import TypedDict

class model_config(TypedDict):
    vocab_size : int
    context_length : int
    num_layers : int
    d_model : int
    num_heads : int
    d_ff : int
    theta : float
    eps : float

class optimizer_config(TypedDict):
    lr : float
    beta1 : float
    beta2 : float
    eps : float
    weight_decay : float

class data_config(TypedDict):
    train_src : str
    valid_src : str

class grad_clip_config(TypedDict):
    max_l2_norm : float

class lr_schedule_config(TypedDict):
    lr_max : float
    lr_min : float
    iteration_warmup : int
    iteration_cos_cycle : int

class train_config(TypedDict):
    max_iteration : int
    batch_size : int
    context_length : int
    seed : int
    device : str
    valid_batches : int

class other_config(TypedDict):
    verbose : bool 
    resume : bool
    results_dir : str
    check_every : int
    log_every : int