"""
MLflow integration for experiment tracking and model registry.
"""

import logging
from typing import Dict, Any, Optional
from pathlib import Path
import json

try:
    import mlflow
    import mlflow.pytorch
    from mlflow.tracking import MlflowClient
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

logger = logging.getLogger(__name__)


class MLflowTracker:
    """MLflow experiment tracker."""

    def __init__(
        self,
        experiment_name: str,
        tracking_uri: Optional[str] = None,
        artifact_location: Optional[str] = None,
    ):
        """
        Initialize MLflow tracker.

        Args:
            experiment_name: Name of experiment
            tracking_uri: MLflow tracking server URI
            artifact_location: Artifact storage location
        """
        if not MLFLOW_AVAILABLE:
            logger.warning("MLflow not available. Install with: pip install mlflow")
            self.enabled = False
            return

        self.enabled = True
        self.experiment_name = experiment_name

        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

        # Create or get experiment
        try:
            self.experiment_id = mlflow.create_experiment(
                experiment_name,
                artifact_location=artifact_location
            )
        except Exception:
            self.experiment_id = mlflow.get_experiment_by_name(experiment_name).experiment_id

        mlflow.set_experiment(experiment_name)

        self.client = MlflowClient()
        self.run_id = None

    def start_run(self, run_name: Optional[str] = None, tags: Optional[Dict] = None):
        """
        Start a new MLflow run.

        Args:
            run_name: Name for this run
            tags: Tags for the run
        """
        if not self.enabled:
            return

        self.run = mlflow.start_run(run_name=run_name)
        self.run_id = self.run.info.run_id

        if tags:
            for key, value in tags.items():
                mlflow.set_tag(key, value)

        logger.info(f"Started MLflow run: {self.run_id}")

    def log_params(self, params: Dict[str, Any]):
        """
        Log parameters.

        Args:
            params: Parameters dictionary
        """
        if not self.enabled:
            return

        for key, value in params.items():
            try:
                mlflow.log_param(key, value)
            except Exception as e:
                logger.warning(f"Failed to log param {key}: {e}")

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        """
        Log metrics.

        Args:
            metrics: Metrics dictionary
            step: Step number
        """
        if not self.enabled:
            return

        for key, value in metrics.items():
            try:
                mlflow.log_metric(key, value, step=step)
            except Exception as e:
                logger.warning(f"Failed to log metric {key}: {e}")

    def log_model(
        self,
        model,
        artifact_path: str = "model",
        registered_model_name: Optional[str] = None,
    ):
        """
        Log model to MLflow.

        Args:
            model: Model to log
            artifact_path: Artifact path
            registered_model_name: Name for model registry
        """
        if not self.enabled:
            return

        try:
            mlflow.pytorch.log_model(
                model,
                artifact_path,
                registered_model_name=registered_model_name,
            )
            logger.info(f"Model logged to MLflow: {artifact_path}")
        except Exception as e:
            logger.error(f"Failed to log model: {e}")

    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None):
        """
        Log artifact file.

        Args:
            local_path: Local file path
            artifact_path: Artifact path in MLflow
        """
        if not self.enabled:
            return

        try:
            mlflow.log_artifact(local_path, artifact_path)
        except Exception as e:
            logger.error(f"Failed to log artifact: {e}")

    def log_dict(self, dictionary: Dict, filename: str):
        """
        Log dictionary as artifact.

        Args:
            dictionary: Dictionary to log
            filename: Filename
        """
        if not self.enabled:
            return

        try:
            mlflow.log_dict(dictionary, filename)
        except Exception as e:
            logger.error(f"Failed to log dict: {e}")

    def end_run(self, status: str = "FINISHED"):
        """
        End MLflow run.

        Args:
            status: Run status
        """
        if not self.enabled:
            return

        mlflow.end_run(status)
        logger.info(f"Ended MLflow run: {self.run_id}")

    def load_model(self, model_uri: str):
        """
        Load model from MLflow.

        Args:
            model_uri: Model URI (e.g., 'models:/model_name/version')

        Returns:
            Loaded model
        """
        if not self.enabled:
            raise RuntimeError("MLflow not available")

        return mlflow.pytorch.load_model(model_uri)


class ModelRegistry:
    """MLflow model registry manager."""

    def __init__(self, tracking_uri: Optional[str] = None):
        """
        Initialize model registry.

        Args:
            tracking_uri: MLflow tracking server URI
        """
        if not MLFLOW_AVAILABLE:
            logger.warning("MLflow not available")
            self.enabled = False
            return

        self.enabled = True

        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

        self.client = MlflowClient()

    def register_model(
        self,
        model_uri: str,
        name: str,
        tags: Optional[Dict] = None,
        description: Optional[str] = None,
    ):
        """
        Register model in registry.

        Args:
            model_uri: Model URI
            name: Model name
            tags: Model tags
            description: Model description

        Returns:
            Registered model version
        """
        if not self.enabled:
            return None

        # Register model
        model_version = mlflow.register_model(model_uri, name)

        # Add tags and description
        if tags:
            for key, value in tags.items():
                self.client.set_model_version_tag(
                    name,
                    model_version.version,
                    key,
                    value
                )

        if description:
            self.client.update_model_version(
                name,
                model_version.version,
                description=description
            )

        logger.info(f"Registered model {name} version {model_version.version}")
        return model_version

    def transition_model_stage(
        self,
        name: str,
        version: str,
        stage: str,
        archive_existing: bool = True,
    ):
        """
        Transition model to a stage.

        Args:
            name: Model name
            version: Model version
            stage: Target stage (Staging, Production, Archived)
            archive_existing: Archive existing models in target stage
        """
        if not self.enabled:
            return

        self.client.transition_model_version_stage(
            name,
            version,
            stage,
            archive_existing_versions=archive_existing
        )

        logger.info(f"Transitioned {name} v{version} to {stage}")

    def get_model_version(self, name: str, version: str):
        """Get model version details."""
        if not self.enabled:
            return None

        return self.client.get_model_version(name, version)

    def get_latest_model_version(self, name: str, stage: Optional[str] = None):
        """
        Get latest model version.

        Args:
            name: Model name
            stage: Stage to filter by (None for any stage)

        Returns:
            Latest model version
        """
        if not self.enabled:
            return None

        versions = self.client.search_model_versions(f"name='{name}'")

        if stage:
            versions = [v for v in versions if v.current_stage == stage]

        if not versions:
            return None

        return max(versions, key=lambda v: v.version)

    def delete_model_version(self, name: str, version: str):
        """Delete a model version."""
        if not self.enabled:
            return

        self.client.delete_model_version(name, version)
        logger.info(f"Deleted model {name} version {version}")


def track_training_run(
    experiment_name: str,
    run_name: str,
    model,
    params: Dict[str, Any],
    metrics: Dict[str, float],
    artifacts: Optional[Dict[str, str]] = None,
    register_model: bool = False,
    model_name: Optional[str] = None,
):
    """
    Track a complete training run in MLflow.

    Args:
        experiment_name: Experiment name
        run_name: Run name
        model: Trained model
        params: Training parameters
        metrics: Training metrics
        artifacts: Additional artifacts to log
        register_model: Whether to register model
        model_name: Name for model registry

    Returns:
        Run ID
    """
    tracker = MLflowTracker(experiment_name)
    tracker.start_run(run_name)

    try:
        # Log parameters
        tracker.log_params(params)

        # Log metrics
        tracker.log_metrics(metrics)

        # Log model
        tracker.log_model(model, registered_model_name=model_name if register_model else None)

        # Log artifacts
        if artifacts:
            for name, path in artifacts.items():
                tracker.log_artifact(path, name)

        tracker.end_run(status="FINISHED")

    except Exception as e:
        logger.error(f"Error in MLflow tracking: {e}")
        tracker.end_run(status="FAILED")
        raise

    return tracker.run_id
