"""
项目管理器 - 实现项目保存和加载功能
"""

import json
import os
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime
from pathlib import Path
import shutil

logger = logging.getLogger(__name__)

class ProjectManager:
    """项目管理器"""
    
    def __init__(self, projects_dir: str = "projects"):
        self.projects_dir = Path(projects_dir)
        self.projects_dir.mkdir(exist_ok=True)
        
        # 项目配置文件
        self.projects_config_file = self.projects_dir / "projects_config.json"
        self.projects_config = self._load_projects_config()
    
    def _load_projects_config(self) -> Dict:
        """加载项目配置"""
        if self.projects_config_file.exists():
            try:
                with open(self.projects_config_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"加载项目配置失败: {e}")
        return {}
    
    def _save_projects_config(self):
        """保存项目配置"""
        try:
            with open(self.projects_config_file, 'w', encoding='utf-8') as f:
                json.dump(self.projects_config, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"保存项目配置失败: {e}")
    
    def create_project(self, project_name: str, description: str = "") -> bool:
        """
        创建新项目
        
        Args:
            project_name: 项目名称
            description: 项目描述
            
        Returns:
            bool: 是否成功
        """
        try:
            # 检查项目名称是否已存在
            if project_name in self.projects_config:
                logger.warning(f"项目已存在: {project_name}")
                return False
            
            # 创建项目目录
            project_dir = self.projects_dir / project_name
            project_dir.mkdir(exist_ok=True)
            
            # 创建项目配置文件
            project_config = {
                'name': project_name,
                'description': description,
                'created_time': datetime.now().isoformat(),
                'last_modified': datetime.now().isoformat(),
                'version': '1.0',
                'status': 'active'
            }
            
            config_file = project_dir / "project_config.json"
            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump(project_config, f, indent=2, ensure_ascii=False)
            
            # 创建数据目录
            data_dir = project_dir / "data"
            data_dir.mkdir(exist_ok=True)
            
            # 更新项目配置
            self.projects_config[project_name] = {
                'path': str(project_dir),
                'created_time': project_config['created_time'],
                'last_modified': project_config['last_modified'],
                'status': 'active'
            }
            
            self._save_projects_config()
            
            logger.info(f"项目创建成功: {project_name}")
            return True
            
        except Exception as e:
            logger.error(f"创建项目失败: {e}")
            return False
    
    def load_project(self, project_name: str) -> bool:
        """
        加载项目
        
        Args:
            project_name: 项目名称
            
        Returns:
            bool: 是否成功
        """
        if project_name not in self.projects_config:
            logger.error(f"项目不存在: {project_name}")
            return False
        
        try:
            project_info = self.projects_config[project_name]
            project_path = Path(project_info['path'])
            
            # 检查项目目录是否存在
            if not project_path.exists():
                logger.error(f"项目目录不存在: {project_path}")
                return False
            
            # 更新最后修改时间
            self.projects_config[project_name]['last_modified'] = datetime.now().isoformat()
            self._save_projects_config()
            
            logger.info(f"项目加载成功: {project_name}")
            return True
            
        except Exception as e:
            logger.error(f"加载项目失败: {e}")
            return False
    
    def save_project(self, project_name: str, project_data: Dict) -> bool:
        """
        保存项目数据
        
        Args:
            project_name: 项目名称
            project_data: 项目数据
            
        Returns:
            bool: 是否成功
        """
        if project_name not in self.projects_config:
            logger.error(f"项目不存在: {project_name}")
            return False
        
        try:
            project_info = self.projects_config[project_name]
            project_path = Path(project_info['path'])
            
            # 保存项目数据
            data_file = project_path / "project_data.json"
            
            # 添加元数据
            project_data_with_meta = {
                'metadata': {
                    'saved_time': datetime.now().isoformat(),
                    'version': '1.0',
                    'project_name': project_name
                },
                'data': project_data
            }
            
            with open(data_file, 'w', encoding='utf-8') as f:
                json.dump(project_data_with_meta, f, indent=2, ensure_ascii=False)
            
            # 更新最后修改时间
            self.projects_config[project_name]['last_modified'] = datetime.now().isoformat()
            self._save_projects_config()
            
            logger.info(f"项目数据保存成功: {project_name}")
            return True
            
        except Exception as e:
            logger.error(f"保存项目数据失败: {e}")
            return False
    
    def get_project_data(self, project_name: str) -> Dict:
        """
        获取项目数据
        
        Args:
            project_name: 项目名称
            
        Returns:
            Dict: 项目数据
        """
        if project_name not in self.projects_config:
            logger.error(f"项目不存在: {project_name}")
            return {}
        
        try:
            project_info = self.projects_config[project_name]
            project_path = Path(project_info['path'])
            
            data_file = project_path / "project_data.json"
            
            if not data_file.exists():
                logger.warning(f"项目数据文件不存在: {data_file}")
                return {}
            
            with open(data_file, 'r', encoding='utf-8') as f:
                project_data = json.load(f)
            
            return project_data.get('data', {})
            
        except Exception as e:
            logger.error(f"获取项目数据失败: {e}")
            return {}
    
    def list_projects(self) -> List[str]:
        """
        列出所有项目
        
        Returns:
            List[str]: 项目名称列表
        """
        return list(self.projects_config.keys())
    
    def delete_project(self, project_name: str) -> bool:
        """
        删除项目
        
        Args:
            project_name: 项目名称
            
        Returns:
            bool: 是否成功
        """
        if project_name not in self.projects_config:
            logger.error(f"项目不存在: {project_name}")
            return False
        
        try:
            project_info = self.projects_config[project_name]
            project_path = Path(project_info['path'])
            
            # 删除项目目录
            if project_path.exists():
                shutil.rmtree(project_path)
            
            # 从配置中移除
            del self.projects_config[project_name]
            self._save_projects_config()
            
            logger.info(f"项目删除成功: {project_name}")
            return True
            
        except Exception as e:
            logger.error(f"删除项目失败: {e}")
            return False
    
    def export_project(self, project_name: str, export_path: str) -> bool:
        """
        导出项目
        
        Args:
            project_name: 项目名称
            export_path: 导出路径
            
        Returns:
            bool: 是否成功
        """
        if project_name not in self.projects_config:
            logger.error(f"项目不存在: {project_name}")
            return False
        
        try:
            project_info = self.projects_config[project_name]
            project_path = Path(project_info['path'])
            
            export_dir = Path(export_path) / project_name
            export_dir.mkdir(parents=True, exist_ok=True)
            
            # 复制项目文件
            for item in project_path.iterdir():
                if item.is_file():
                    shutil.copy2(item, export_dir / item.name)
                elif item.is_dir():
                    shutil.copytree(item, export_dir / item.name, dirs_exist_ok=True)
            
            logger.info(f"项目导出成功: {project_name} -> {export_path}")
            return True
            
        except Exception as e:
            logger.error(f"导出项目失败: {e}")
            return False
    
    def import_project(self, import_path: str, project_name: str = None) -> bool:
        """
        导入项目
        
        Args:
            import_path: 导入路径
            project_name: 项目名称（如果为None，则使用导入目录名）
            
        Returns:
            bool: 是否成功
        """
        try:
            import_dir = Path(import_path)
            
            if not import_dir.exists():
                logger.error(f"导入目录不存在: {import_path}")
                return False
            
            # 确定项目名称
            if project_name is None:
                project_name = import_dir.name
            
            # 检查项目是否已存在
            if project_name in self.projects_config:
                logger.warning(f"项目已存在: {project_name}")
                return False
            
            # 创建项目目录
            project_dir = self.projects_dir / project_name
            project_dir.mkdir(exist_ok=True)
            
            # 复制项目文件
            for item in import_dir.iterdir():
                if item.is_file():
                    shutil.copy2(item, project_dir / item.name)
                elif item.is_dir():
                    shutil.copytree(item, project_dir / item.name, dirs_exist_ok=True)
            
            # 更新项目配置
            self.projects_config[project_name] = {
                'path': str(project_dir),
                'created_time': datetime.now().isoformat(),
                'last_modified': datetime.now().isoformat(),
                'status': 'active'
            }
            
            self._save_projects_config()
            
            logger.info(f"项目导入成功: {import_path} -> {project_name}")
            return True
            
        except Exception as e:
            logger.error(f"导入项目失败: {e}")
            return False
    
    def get_project_info(self, project_name: str) -> Dict:
        """
        获取项目信息
        
        Args:
            project_name: 项目名称
            
        Returns:
            Dict: 项目信息
        """
        if project_name not in self.projects_config:
            return {}
        
        project_info = self.projects_config[project_name].copy()
        
        # 添加项目配置信息
        project_path = Path(project_info['path'])
        config_file = project_path / "project_config.json"
        
        if config_file.exists():
            try:
                with open(config_file, 'r', encoding='utf-8') as f:
                    project_config = json.load(f)
                project_info.update(project_config)
            except Exception as e:
                logger.warning(f"读取项目配置失败: {e}")
        
        # 计算项目大小
        project_size = self._calculate_project_size(project_path)
        project_info['size_mb'] = project_size
        
        return project_info
    
    def _calculate_project_size(self, project_path: Path) -> float:
        """计算项目大小（MB）"""
        total_size = 0
        
        for file_path in project_path.rglob('*'):
            if file_path.is_file():
                total_size += file_path.stat().st_size
        
        return total_size / (1024 * 1024)  # 转换为MB
    
    def get_projects_statistics(self) -> Dict[str, Any]:
        """
        获取项目统计信息
        
        Returns:
            Dict[str, Any]: 统计信息
        """
        total_projects = len(self.projects_config)
        
        # 按状态统计
        status_counts = {}
        for project_info in self.projects_config.values():
            status = project_info.get('status', 'unknown')
            status_counts[status] = status_counts.get(status, 0) + 1
        
        # 按创建时间统计
        creation_dates = []
        for project_info in self.projects_config.values():
            created_time = project_info.get('created_time')
            if created_time:
                try:
                    creation_dates.append(datetime.fromisoformat(created_time).date())
                except:
                    pass
        
        return {
            'total_projects': total_projects,
            'status_distribution': status_counts,
            'creation_date_range': {
                'earliest': min(creation_dates) if creation_dates else None,
                'latest': max(creation_dates) if creation_dates else None
            },
            'total_size_mb': sum(
                self._calculate_project_size(Path(info['path'])) 
                for info in self.projects_config.values()
            )
        }

# 全局实例
project_manager = ProjectManager()