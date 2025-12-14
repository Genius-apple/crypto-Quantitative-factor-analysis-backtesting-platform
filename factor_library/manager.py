"""
因子库管理器 - 负责因子的存储、检索和管理
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
import json
import os
import logging
from datetime import datetime
import pickle
import hashlib
from pathlib import Path

from ..factor_building.base import Factor
from ..config import settings

logger = logging.getLogger(__name__)

class FactorLibraryManager:
    """因子库管理器"""
    
    def __init__(self, library_path: str = "factor_library"):
        self.library_path = Path(library_path)
        self.library_path.mkdir(exist_ok=True)
        
        # 因子存储结构
        self.factors_metadata_file = self.library_path / "factors_metadata.json"
        self.factors_data_dir = self.library_path / "factors_data"
        self.factors_data_dir.mkdir(exist_ok=True)
        
        # 加载因子元数据
        self.factors_metadata = self._load_factors_metadata()
    
    def _load_factors_metadata(self) -> Dict:
        """加载因子元数据"""
        if self.factors_metadata_file.exists():
            try:
                with open(self.factors_metadata_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"加载因子元数据失败: {e}")
        return {}
    
    def _save_factors_metadata(self):
        """保存因子元数据"""
        try:
            with open(self.factors_metadata_file, 'w', encoding='utf-8') as f:
                json.dump(self.factors_metadata, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"保存因子元数据失败: {e}")
    
    def add_factor(self, factor: Factor, factor_data: pd.DataFrame, 
                  evaluation_results: Dict = None, 
                  tags: List[str] = None, 
                  description: str = "") -> str:
        """
        添加因子到因子库
        
        Args:
            factor: 因子对象
            factor_data: 因子数据
            evaluation_results: 因子评估结果
            tags: 因子标签
            description: 因子描述
            
        Returns:
            str: 因子ID
        """
        try:
            # 生成因子ID
            factor_id = self._generate_factor_id(factor.name, factor.parameters)
            
            # 创建因子元数据
            factor_metadata = {
                'factor_id': factor_id,
                'name': factor.name,
                'parameters': factor.parameters,
                'created_time': datetime.now().isoformat(),
                'last_updated': datetime.now().isoformat(),
                'tags': tags or [],
                'description': description,
                'data_shape': factor_data.shape,
                'data_columns': list(factor_data.columns),
                'evaluation_results': evaluation_results or {},
                'version': 1,
                'is_active': True
            }
            
            # 保存因子数据
            factor_data_file = self.factors_data_dir / f"{factor_id}.pkl"
            with open(factor_data_file, 'wb') as f:
                pickle.dump(factor_data, f)
            
            # 更新元数据
            self.factors_metadata[factor_id] = factor_metadata
            self._save_factors_metadata()
            
            logger.info(f"因子已添加到因子库: {factor.name} (ID: {factor_id})")
            return factor_id
            
        except Exception as e:
            logger.error(f"添加因子失败: {e}")
            raise
    
    def get_factor(self, factor_id: str) -> Tuple[Factor, pd.DataFrame]:
        """
        获取因子及其数据
        
        Args:
            factor_id: 因子ID
            
        Returns:
            Tuple[Factor, pd.DataFrame]: 因子对象和因子数据
        """
        if factor_id not in self.factors_metadata:
            raise ValueError(f"因子不存在: {factor_id}")
        
        try:
            # 加载因子数据
            factor_data_file = self.factors_data_dir / f"{factor_id}.pkl"
            with open(factor_data_file, 'rb') as f:
                factor_data = pickle.load(f)
            
            # 创建因子对象
            metadata = self.factors_metadata[factor_id]
            factor = Factor(
                name=metadata['name'],
                parameters=metadata['parameters']
            )
            
            return factor, factor_data
            
        except Exception as e:
            logger.error(f"获取因子失败: {e}")
            raise
    
    def get_factor_metadata(self, factor_id: str) -> Dict:
        """获取因子元数据"""
        return self.factors_metadata.get(factor_id, {})
    
    def list_factors(self, active_only: bool = True, 
                    tags: List[str] = None) -> List[Dict]:
        """
        列出因子
        
        Args:
            active_only: 是否只显示活跃因子
            tags: 按标签筛选
            
        Returns:
            List[Dict]: 因子列表
        """
        factors = []
        
        for factor_id, metadata in self.factors_metadata.items():
            # 筛选活跃因子
            if active_only and not metadata.get('is_active', True):
                continue
            
            # 筛选标签
            if tags:
                factor_tags = set(metadata.get('tags', []))
                if not any(tag in factor_tags for tag in tags):
                    continue
            
            factors.append(metadata)
        
        return sorted(factors, key=lambda x: x['created_time'], reverse=True)
    
    def update_factor(self, factor_id: str, factor_data: pd.DataFrame = None,
                     evaluation_results: Dict = None, 
                     tags: List[str] = None,
                     description: str = None) -> bool:
        """
        更新因子
        
        Args:
            factor_id: 因子ID
            factor_data: 新的因子数据
            evaluation_results: 新的评估结果
            tags: 新的标签
            description: 新的描述
            
        Returns:
            bool: 是否成功
        """
        if factor_id not in self.factors_metadata:
            logger.error(f"因子不存在: {factor_id}")
            return False
        
        try:
            metadata = self.factors_metadata[factor_id]
            
            # 更新因子数据
            if factor_data is not None:
                factor_data_file = self.factors_data_dir / f"{factor_id}.pkl"
                with open(factor_data_file, 'wb') as f:
                    pickle.dump(factor_data, f)
                
                metadata['data_shape'] = factor_data.shape
                metadata['data_columns'] = list(factor_data.columns)
            
            # 更新评估结果
            if evaluation_results is not None:
                metadata['evaluation_results'] = evaluation_results
            
            # 更新标签
            if tags is not None:
                metadata['tags'] = tags
            
            # 更新描述
            if description is not None:
                metadata['description'] = description
            
            # 更新版本和时间
            metadata['version'] += 1
            metadata['last_updated'] = datetime.now().isoformat()
            
            self._save_factors_metadata()
            logger.info(f"因子已更新: {factor_id}")
            return True
            
        except Exception as e:
            logger.error(f"更新因子失败: {e}")
            return False
    
    def delete_factor(self, factor_id: str) -> bool:
        """删除因子"""
        if factor_id not in self.factors_metadata:
            logger.error(f"因子不存在: {factor_id}")
            return False
        
        try:
            # 删除因子数据文件
            factor_data_file = self.factors_data_dir / f"{factor_id}.pkl"
            if factor_data_file.exists():
                factor_data_file.unlink()
            
            # 删除元数据
            del self.factors_metadata[factor_id]
            self._save_factors_metadata()
            
            logger.info(f"因子已删除: {factor_id}")
            return True
            
        except Exception as e:
            logger.error(f"删除因子失败: {e}")
            return False
    
    def deactivate_factor(self, factor_id: str) -> bool:
        """停用因子"""
        if factor_id not in self.factors_metadata:
            logger.error(f"因子不存在: {factor_id}")
            return False
        
        self.factors_metadata[factor_id]['is_active'] = False
        self._save_factors_metadata()
        logger.info(f"因子已停用: {factor_id}")
        return True
    
    def activate_factor(self, factor_id: str) -> bool:
        """激活因子"""
        if factor_id not in self.factors_metadata:
            logger.error(f"因子不存在: {factor_id}")
            return False
        
        self.factors_metadata[factor_id]['is_active'] = True
        self._save_factors_metadata()
        logger.info(f"因子已激活: {factor_id}")
        return True
    
    def search_factors(self, query: str, search_fields: List[str] = None) -> List[Dict]:
        """
        搜索因子
        
        Args:
            query: 搜索查询
            search_fields: 搜索字段 (name, description, tags)
            
        Returns:
            List[Dict]: 搜索结果
        """
        if search_fields is None:
            search_fields = ['name', 'description', 'tags']
        
        results = []
        query_lower = query.lower()
        
        for factor_id, metadata in self.factors_metadata.items():
            if not metadata.get('is_active', True):
                continue
            
            match_found = False
            
            for field in search_fields:
                if field == 'name' and query_lower in metadata.get('name', '').lower():
                    match_found = True
                    break
                elif field == 'description' and query_lower in metadata.get('description', '').lower():
                    match_found = True
                    break
                elif field == 'tags':
                    factor_tags = [tag.lower() for tag in metadata.get('tags', [])]
                    if any(query_lower in tag for tag in factor_tags):
                        match_found = True
                        break
            
            if match_found:
                results.append(metadata)
        
        return results
    
    def get_factor_statistics(self) -> Dict:
        """获取因子库统计信息"""
        total_factors = len(self.factors_metadata)
        active_factors = sum(1 for m in self.factors_metadata.values() if m.get('is_active', True))
        
        # 按标签统计
        tag_stats = {}
        for metadata in self.factors_metadata.values():
            for tag in metadata.get('tags', []):
                tag_stats[tag] = tag_stats.get(tag, 0) + 1
        
        # 按创建时间统计
        creation_dates = [datetime.fromisoformat(m['created_time']).date() 
                         for m in self.factors_metadata.values()]
        
        return {
            'total_factors': total_factors,
            'active_factors': active_factors,
            'inactive_factors': total_factors - active_factors,
            'tag_statistics': tag_stats,
            'creation_date_range': {
                'earliest': min(creation_dates) if creation_dates else None,
                'latest': max(creation_dates) if creation_dates else None
            }
        }
    
    def _generate_factor_id(self, name: str, parameters: Dict) -> str:
        """生成因子ID"""
        # 基于名称和参数生成唯一ID
        param_str = json.dumps(parameters, sort_keys=True)
        id_string = f"{name}_{param_str}"
        
        # 使用哈希生成短ID
        return hashlib.md5(id_string.encode()).hexdigest()[:12]
    
    def export_library(self, export_path: str) -> bool:
        """导出因子库"""
        try:
            export_dir = Path(export_path)
            export_dir.mkdir(exist_ok=True)
            
            # 导出元数据
            with open(export_dir / "factors_metadata.json", 'w', encoding='utf-8') as f:
                json.dump(self.factors_metadata, f, indent=2, ensure_ascii=False)
            
            # 导出因子数据
            data_export_dir = export_dir / "factors_data"
            data_export_dir.mkdir(exist_ok=True)
            
            for factor_id in self.factors_metadata.keys():
                factor_data_file = self.factors_data_dir / f"{factor_id}.pkl"
                if factor_data_file.exists():
                    import shutil
                    shutil.copy2(factor_data_file, data_export_dir / f"{factor_id}.pkl")
            
            logger.info(f"因子库已导出到: {export_path}")
            return True
            
        except Exception as e:
            logger.error(f"导出因子库失败: {e}")
            return False
    
    def import_library(self, import_path: str, merge: bool = True) -> bool:
        """导入因子库"""
        try:
            import_dir = Path(import_path)
            
            # 加载导入的元数据
            import_metadata_file = import_dir / "factors_metadata.json"
            if not import_metadata_file.exists():
                logger.error("导入文件不存在")
                return False
            
            with open(import_metadata_file, 'r', encoding='utf-8') as f:
                import_metadata = json.load(f)
            
            # 合并或替换元数据
            if merge:
                self.factors_metadata.update(import_metadata)
            else:
                self.factors_metadata = import_metadata
            
            # 导入因子数据
            import_data_dir = import_dir / "factors_data"
            if import_data_dir.exists():
                for factor_id in import_metadata.keys():
                    import_data_file = import_data_dir / f"{factor_id}.pkl"
                    if import_data_file.exists():
                        import shutil
                        shutil.copy2(import_data_file, self.factors_data_dir / f"{factor_id}.pkl")
            
            self._save_factors_metadata()
            logger.info(f"因子库已从 {import_path} 导入")
            return True
            
        except Exception as e:
            logger.error(f"导入因子库失败: {e}")
            return False

# 全局实例
factor_library_manager = FactorLibraryManager()