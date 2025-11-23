"""
Enhanced distributed training with multi-GPU and multi-node support.
"""

import os
import logging
import torch
import torch.distributed as dist
from typing import Optional, Dict, Any
from contextlib import contextmanager

logger = logging.getLogger(__name__)


class DistributedConfig:
    """Configuration for distributed training."""

    def __init__(
        self,
        backend: str = "nccl",
        world_size: Optional[int] = None,
        rank: Optional[int] = None,
        local_rank: Optional[int] = None,
        master_addr: str = "localhost",
        master_port: str = "12355",
    ):
        """
        Initialize distributed config.

        Args:
            backend: Distributed backend (nccl, gloo, mpi)
            world_size: Total number of processes
            rank: Global rank of current process
            local_rank: Local rank on current node
            master_addr: Master node address
            master_port: Master node port
        """
        self.backend = backend
        self.world_size = world_size or int(os.environ.get("WORLD_SIZE", 1))
        self.rank = rank or int(os.environ.get("RANK", 0))
        self.local_rank = local_rank or int(os.environ.get("LOCAL_RANK", 0))
        self.master_addr = os.environ.get("MASTER_ADDR", master_addr)
        self.master_port = os.environ.get("MASTER_PORT", master_port)

    @property
    def is_distributed(self) -> bool:
        """Check if running in distributed mode."""
        return self.world_size > 1

    @property
    def is_main_process(self) -> bool:
        """Check if this is the main process."""
        return self.rank == 0


class DistributedTrainingManager:
    """Manage distributed training setup and coordination."""

    def __init__(self, config: Optional[DistributedConfig] = None):
        """
        Initialize distributed training manager.

        Args:
            config: Distributed configuration
        """
        self.config = config or DistributedConfig()
        self.is_initialized = False

    def setup(self):
        """Setup distributed training environment."""
        if not self.config.is_distributed:
            logger.info("Running in single-process mode")
            return

        # Set environment variables
        os.environ["MASTER_ADDR"] = self.config.master_addr
        os.environ["MASTER_PORT"] = self.config.master_port

        # Initialize process group
        logger.info(
            f"Initializing distributed training: "
            f"rank={self.config.rank}, "
            f"world_size={self.config.world_size}, "
            f"backend={self.config.backend}"
        )

        dist.init_process_group(
            backend=self.config.backend,
            init_method=f"env://",
            world_size=self.config.world_size,
            rank=self.config.rank,
        )

        # Set device
        if torch.cuda.is_available():
            torch.cuda.set_device(self.config.local_rank)

        self.is_initialized = True

        logger.info(f"Distributed training initialized on rank {self.config.rank}")

    def cleanup(self):
        """Cleanup distributed training."""
        if self.is_initialized:
            dist.destroy_process_group()
            logger.info("Distributed training cleaned up")

    def wrap_model(self, model: torch.nn.Module) -> torch.nn.Module:
        """
        Wrap model for distributed training.

        Args:
            model: Model to wrap

        Returns:
            Wrapped model
        """
        if not self.config.is_distributed:
            return model

        device = torch.device(f"cuda:{self.config.local_rank}")
        model = model.to(device)

        # Wrap with DistributedDataParallel
        from torch.nn.parallel import DistributedDataParallel as DDP

        model = DDP(
            model,
            device_ids=[self.config.local_rank],
            output_device=self.config.local_rank,
            find_unused_parameters=False,
        )

        logger.info(f"Model wrapped with DDP on rank {self.config.rank}")

        return model

    def create_dataloader(
        self,
        dataset,
        batch_size: int,
        shuffle: bool = True,
        num_workers: int = 4,
        **kwargs
    ):
        """
        Create distributed dataloader.

        Args:
            dataset: Dataset
            batch_size: Batch size per process
            shuffle: Whether to shuffle
            num_workers: Number of data loading workers
            **kwargs: Additional dataloader arguments

        Returns:
            DataLoader
        """
        from torch.utils.data import DataLoader
        from torch.utils.data.distributed import DistributedSampler

        if self.config.is_distributed:
            sampler = DistributedSampler(
                dataset,
                num_replicas=self.config.world_size,
                rank=self.config.rank,
                shuffle=shuffle,
            )
            shuffle = False  # Sampler handles shuffling
        else:
            sampler = None

        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            **kwargs
        )

        return dataloader

    def barrier(self):
        """Synchronize all processes."""
        if self.config.is_distributed:
            dist.barrier()

    def all_reduce(self, tensor: torch.Tensor, op=dist.ReduceOp.SUM):
        """
        All-reduce tensor across processes.

        Args:
            tensor: Tensor to reduce
            op: Reduce operation

        Returns:
            Reduced tensor
        """
        if self.config.is_distributed:
            dist.all_reduce(tensor, op=op)
        return tensor

    def gather(self, tensor: torch.Tensor, dst: int = 0):
        """
        Gather tensors from all processes.

        Args:
            tensor: Tensor to gather
            dst: Destination rank

        Returns:
            List of gathered tensors (only on dst rank)
        """
        if not self.config.is_distributed:
            return [tensor]

        if self.config.rank == dst:
            gathered = [torch.zeros_like(tensor) for _ in range(self.config.world_size)]
        else:
            gathered = None

        dist.gather(tensor, gathered, dst=dst)

        return gathered

    def broadcast(self, tensor: torch.Tensor, src: int = 0):
        """
        Broadcast tensor from source to all processes.

        Args:
            tensor: Tensor to broadcast
            src: Source rank

        Returns:
            Broadcasted tensor
        """
        if self.config.is_distributed:
            dist.broadcast(tensor, src=src)
        return tensor

    @contextmanager
    def main_process_first(self):
        """Context manager to execute code on main process first."""
        if self.config.is_main_process:
            yield
        if self.config.is_distributed:
            dist.barrier()
        if not self.config.is_main_process:
            yield


class DeepSpeedManager:
    """Manage DeepSpeed for efficient distributed training."""

    def __init__(self):
        """Initialize DeepSpeed manager."""
        try:
            import deepspeed
            self.available = True
        except ImportError:
            self.available = False
            logger.warning("DeepSpeed not available")

    def get_config(
        self,
        fp16: bool = True,
        zero_stage: int = 2,
        gradient_accumulation_steps: int = 1,
    ) -> Dict[str, Any]:
        """
        Get DeepSpeed configuration.

        Args:
            fp16: Use FP16 training
            zero_stage: ZeRO optimization stage (0, 1, 2, or 3)
            gradient_accumulation_steps: Gradient accumulation steps

        Returns:
            DeepSpeed config dictionary
        """
        config = {
            "train_batch_size": "auto",
            "train_micro_batch_size_per_gpu": "auto",
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "steps_per_print": 100,
            "wall_clock_breakdown": False,
        }

        if fp16:
            config["fp16"] = {
                "enabled": True,
                "loss_scale": 0,
                "initial_scale_power": 16,
                "loss_scale_window": 1000,
                "hysteresis": 2,
                "min_loss_scale": 1,
            }

        if zero_stage > 0:
            config["zero_optimization"] = {
                "stage": zero_stage,
                "offload_optimizer": {
                    "device": "cpu" if zero_stage == 3 else "none",
                },
                "offload_param": {
                    "device": "cpu" if zero_stage == 3 else "none",
                },
                "overlap_comm": True,
                "contiguous_gradients": True,
                "sub_group_size": 1e9,
                "reduce_bucket_size": "auto",
                "stage3_prefetch_bucket_size": "auto",
                "stage3_param_persistence_threshold": "auto",
                "stage3_max_live_parameters": 1e9,
                "stage3_max_reuse_distance": 1e9,
            }

        config["optimizer"] = {
            "type": "AdamW",
            "params": {
                "lr": "auto",
                "betas": "auto",
                "eps": "auto",
                "weight_decay": "auto",
            },
        }

        config["scheduler"] = {
            "type": "WarmupLR",
            "params": {
                "warmup_min_lr": "auto",
                "warmup_max_lr": "auto",
                "warmup_num_steps": "auto",
            },
        }

        return config


class GradientAccumulation:
    """Gradient accumulation for large batch training."""

    def __init__(self, steps: int = 1):
        """
        Initialize gradient accumulation.

        Args:
            steps: Number of accumulation steps
        """
        self.steps = steps
        self.current_step = 0

    def should_update(self) -> bool:
        """Check if optimizer should update."""
        self.current_step += 1

        if self.current_step >= self.steps:
            self.current_step = 0
            return True

        return False

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        """Scale loss for accumulation."""
        return loss / self.steps
