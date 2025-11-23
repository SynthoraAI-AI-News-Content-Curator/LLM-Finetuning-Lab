"""
Automated backup and disaster recovery for models and data.
"""

import os
import shutil
import logging
from typing import Optional, List
from pathlib import Path
from datetime import datetime
import json
import tarfile

logger = logging.getLogger(__name__)


class BackupManager:
    """Manage backups for models, checkpoints, and data."""

    def __init__(
        self,
        backup_dir: str = "backups",
        max_backups: int = 10,
        s3_bucket: Optional[str] = None,
        gcs_bucket: Optional[str] = None,
    ):
        """
        Initialize backup manager.

        Args:
            backup_dir: Local backup directory
            max_backups: Maximum number of backups to retain
            s3_bucket: AWS S3 bucket for cloud backups
            gcs_bucket: Google Cloud Storage bucket
        """
        self.backup_dir = Path(backup_dir)
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        self.max_backups = max_backups
        self.s3_bucket = s3_bucket
        self.gcs_bucket = gcs_bucket

    def create_backup(
        self,
        source_dir: str,
        backup_name: Optional[str] = None,
        compress: bool = True,
    ) -> str:
        """
        Create backup of directory.

        Args:
            source_dir: Source directory to backup
            backup_name: Name for backup (default: timestamp)
            compress: Whether to compress backup

        Returns:
            Path to backup
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_name = backup_name or f"backup_{timestamp}"

        if compress:
            backup_path = self.backup_dir / f"{backup_name}.tar.gz"
            logger.info(f"Creating compressed backup: {backup_path}")

            with tarfile.open(backup_path, "w:gz") as tar:
                tar.add(source_dir, arcname=Path(source_dir).name)

        else:
            backup_path = self.backup_dir / backup_name
            logger.info(f"Creating backup: {backup_path}")
            shutil.copytree(source_dir, backup_path)

        # Save metadata
        metadata = {
            "backup_name": backup_name,
            "source_dir": source_dir,
            "timestamp": timestamp,
            "compressed": compress,
        }

        metadata_path = backup_path.parent / f"{backup_name}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Backup created successfully: {backup_path}")

        # Cleanup old backups
        self._cleanup_old_backups()

        # Upload to cloud if configured
        if self.s3_bucket:
            self._upload_to_s3(backup_path)
        if self.gcs_bucket:
            self._upload_to_gcs(backup_path)

        return str(backup_path)

    def restore_backup(
        self,
        backup_path: str,
        restore_dir: str,
    ):
        """
        Restore from backup.

        Args:
            backup_path: Path to backup
            restore_dir: Directory to restore to
        """
        backup_path = Path(backup_path)

        if not backup_path.exists():
            raise FileNotFoundError(f"Backup not found: {backup_path}")

        logger.info(f"Restoring backup from {backup_path} to {restore_dir}")

        restore_dir = Path(restore_dir)
        restore_dir.mkdir(parents=True, exist_ok=True)

        if backup_path.suffix == '.gz':
            # Decompress
            with tarfile.open(backup_path, "r:gz") as tar:
                tar.extractall(restore_dir)
        else:
            # Copy directory
            shutil.copytree(backup_path, restore_dir, dirs_exist_ok=True)

        logger.info("Backup restored successfully")

    def list_backups(self) -> List[dict]:
        """
        List all available backups.

        Returns:
            List of backup metadata
        """
        backups = []

        for metadata_file in self.backup_dir.glob("*_metadata.json"):
            try:
                with open(metadata_file) as f:
                    metadata = json.load(f)
                backups.append(metadata)
            except Exception as e:
                logger.warning(f"Failed to read metadata {metadata_file}: {e}")

        return sorted(backups, key=lambda x: x['timestamp'], reverse=True)

    def _cleanup_old_backups(self):
        """Remove old backups exceeding max_backups."""
        backups = self.list_backups()

        if len(backups) > self.max_backups:
            to_delete = backups[self.max_backups:]

            for backup in to_delete:
                backup_name = backup['backup_name']
                logger.info(f"Removing old backup: {backup_name}")

                # Remove backup file
                if backup['compressed']:
                    backup_path = self.backup_dir / f"{backup_name}.tar.gz"
                else:
                    backup_path = self.backup_dir / backup_name

                if backup_path.exists():
                    if backup_path.is_file():
                        backup_path.unlink()
                    else:
                        shutil.rmtree(backup_path)

                # Remove metadata
                metadata_path = self.backup_dir / f"{backup_name}_metadata.json"
                if metadata_path.exists():
                    metadata_path.unlink()

    def _upload_to_s3(self, file_path: Path):
        """Upload backup to S3."""
        try:
            import boto3

            s3 = boto3.client('s3')
            key = f"backups/{file_path.name}"

            logger.info(f"Uploading backup to S3: s3://{self.s3_bucket}/{key}")

            s3.upload_file(str(file_path), self.s3_bucket, key)

            logger.info("S3 upload completed")

        except Exception as e:
            logger.error(f"Failed to upload to S3: {e}")

    def _upload_to_gcs(self, file_path: Path):
        """Upload backup to Google Cloud Storage."""
        try:
            from google.cloud import storage

            client = storage.Client()
            bucket = client.bucket(self.gcs_bucket)
            blob = bucket.blob(f"backups/{file_path.name}")

            logger.info(f"Uploading backup to GCS: gs://{self.gcs_bucket}/backups/{file_path.name}")

            blob.upload_from_filename(str(file_path))

            logger.info("GCS upload completed")

        except Exception as e:
            logger.error(f"Failed to upload to GCS: {e}")


class DisasterRecovery:
    """Disaster recovery procedures."""

    def __init__(self, backup_manager: BackupManager):
        """
        Initialize disaster recovery.

        Args:
            backup_manager: Backup manager instance
        """
        self.backup_manager = backup_manager

    def create_recovery_point(
        self,
        model_dir: str,
        checkpoint_dir: str,
        data_dir: str,
    ) -> dict:
        """
        Create complete recovery point.

        Args:
            model_dir: Model directory
            checkpoint_dir: Checkpoint directory
            data_dir: Data directory

        Returns:
            Recovery point metadata
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        recovery_point_name = f"recovery_point_{timestamp}"

        logger.info(f"Creating recovery point: {recovery_point_name}")

        backups = {
            'model': self.backup_manager.create_backup(
                model_dir,
                f"{recovery_point_name}_model"
            ),
            'checkpoint': self.backup_manager.create_backup(
                checkpoint_dir,
                f"{recovery_point_name}_checkpoint"
            ),
            'data': self.backup_manager.create_backup(
                data_dir,
                f"{recovery_point_name}_data"
            ),
        }

        recovery_point = {
            'name': recovery_point_name,
            'timestamp': timestamp,
            'backups': backups,
        }

        # Save recovery point metadata
        metadata_path = self.backup_manager.backup_dir / f"{recovery_point_name}.json"
        with open(metadata_path, 'w') as f:
            json.dump(recovery_point, f, indent=2)

        logger.info(f"Recovery point created: {recovery_point_name}")

        return recovery_point

    def restore_recovery_point(
        self,
        recovery_point_name: str,
        restore_base_dir: str,
    ):
        """
        Restore from recovery point.

        Args:
            recovery_point_name: Recovery point name
            restore_base_dir: Base directory for restoration
        """
        metadata_path = self.backup_manager.backup_dir / f"{recovery_point_name}.json"

        if not metadata_path.exists():
            raise FileNotFoundError(f"Recovery point not found: {recovery_point_name}")

        with open(metadata_path) as f:
            recovery_point = json.load(f)

        logger.info(f"Restoring recovery point: {recovery_point_name}")

        restore_base_dir = Path(restore_base_dir)

        # Restore each component
        for component, backup_path in recovery_point['backups'].items():
            restore_dir = restore_base_dir / component
            logger.info(f"Restoring {component} to {restore_dir}")

            self.backup_manager.restore_backup(backup_path, str(restore_dir))

        logger.info("Recovery point restored successfully")
