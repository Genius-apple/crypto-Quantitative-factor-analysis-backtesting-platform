"""
因子版本控制系统 - 实现因子版本控制和更新机制
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
import json
import os
import logging
from datetime import datetime
import hashlib
from pathlib import Path

logger = logging.getLogger(__name__)

class FactorVersionControl:
    """因子版本控制系统"""
    
    def __init__(self, version_history_path: str = "factor_versions"):
        self.version_history_path = Path(version_history_path)
        self.version_history_path.mkdir(exist_ok=True)
        
        # 版本历史文件
        self.version_history_file = self.version_history_path / "version_history.json"
        self.version_history = self._load_version_history()
    
    def _load_version_history(self) -> Dict:
        """加载版本历史"""
        if self.version_history_file.exists():
            try:
                with open(self.version_history_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"加载版本历史失败: {e}")
        return {}
    
    def _save_version_history(self):
        """保存版本历史"""
        try:
            with open(self.version_history_file, 'w', encoding='utf-8') as f:
                json.dump(self.version_history, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"保存版本历史失败: {e}")
    
    def create_version(self, factor_id: str, factor_data: pd.DataFrame,
                      metadata: Dict, version_notes: str = "") -> str:
        """
        创建因子版本
        
        Args:
            factor_id: 因子ID
            factor_data: 因子数据
            metadata: 因子元数据
            version_notes: 版本说明
            
        Returns:
            str: 版本号
        """
        try:
            # 生成版本号
            version_number = self._generate_version_number(factor_id)
            
            # 创建版本记录
            version_record = {
                'version_number': version_number,
                'factor_id': factor_id,
                'created_time': datetime.now().isoformat(),
                'version_notes': version_notes,
                'metadata_snapshot': metadata.copy(),
                'data_hash': self._calculate_data_hash(factor_data),
                'data_shape': factor_data.shape,
                'data_columns': list(factor_data.columns)
            }
            
            # 保存版本数据
            version_data_file = self.version_history_path / f"{factor_id}_{version_number}.pkl"
            factor_data.to_pickle(version_data_file)
            
            # 更新版本历史
            if factor_id not in self.version_history:
                self.version_history[factor_id] = {}
            
            self.version_history[factor_id][version_number] = version_record
            self._save_version_history()
            
            logger.info(f"创建因子版本: {factor_id} v{version_number}")
            return version_number
            
        except Exception as e:
            logger.error(f"创建版本失败: {e}")
            raise
    
    def get_version(self, factor_id: str, version_number: str) -> Tuple[pd.DataFrame, Dict]:
        """
        获取特定版本的因子数据
        
        Args:
            factor_id: 因子ID
            version_number: 版本号
            
        Returns:
            Tuple[pd.DataFrame, Dict]: 因子数据和元数据
        """
        if factor_id not in self.version_history:
            raise ValueError(f"因子不存在: {factor_id}")
        
        if version_number not in self.version_history[factor_id]:
            raise ValueError(f"版本不存在: {version_number}")
        
        try:
            # 加载版本数据
            version_data_file = self.version_history_path / f"{factor_id}_{version_number}.pkl"
            factor_data = pd.read_pickle(version_data_file)
            
            # 获取版本元数据
            version_metadata = self.version_history[factor_id][version_number]
            
            return factor_data, version_metadata
            
        except Exception as e:
            logger.error(f"获取版本失败: {e}")
            raise
    
    def list_versions(self, factor_id: str) -> List[Dict]:
        """
        列出因子的所有版本
        
        Args:
            factor_id: 因子ID
            
        Returns:
            List[Dict]: 版本列表
        """
        if factor_id not in self.version_history:
            return []
        
        versions = list(self.version_history[factor_id].values())
        
        # 按创建时间排序
        versions.sort(key=lambda x: x['created_time'], reverse=True)
        
        return versions
    
    def compare_versions(self, factor_id: str, version1: str, version2: str) -> Dict[str, Any]:
        """
        比较两个版本
        
        Args:
            factor_id: 因子ID
            version1: 版本1
            version2: 版本2
            
        Returns:
            Dict[str, Any]: 比较结果
        """
        try:
            # 获取两个版本的数据
            data1, metadata1 = self.get_version(factor_id, version1)
            data2, metadata2 = self.get_version(factor_id, version2)
            
            comparison = {
                'factor_id': factor_id,
                'versions': [version1, version2],
                'comparison_time': datetime.now().isoformat(),
                'data_comparison': {},
                'metadata_comparison': {}
            }
            
            # 数据比较
            comparison['data_comparison'] = self._compare_data(data1, data2)
            
            # 元数据比较
            comparison['metadata_comparison'] = self._compare_metadata(metadata1, metadata2)
            
            # 总体评价
            comparison['overall_changes'] = self._summarize_changes(comparison)
            
            return comparison
            
        except Exception as e:
            logger.error(f"比较版本失败: {e}")
            raise
    
    def rollback_to_version(self, factor_id: str, version_number: str,
                          library_manager) -> bool:
        """
        回滚到指定版本
        
        Args:
            factor_id: 因子ID
            version_number: 版本号
            library_manager: 因子库管理器实例
            
        Returns:
            bool: 是否成功
        """
        try:
            # 获取版本数据
            factor_data, version_metadata = self.get_version(factor_id, version_number)
            
            # 更新因子库中的因子
            success = library_manager.update_factor(
                factor_id=factor_id,
                factor_data=factor_data,
                evaluation_results=version_metadata['metadata_snapshot'].get('evaluation_results', {}),
                tags=version_metadata['metadata_snapshot'].get('tags', []),
                description=version_metadata['metadata_snapshot'].get('description', '')
            )
            
            if success:
                logger.info(f"因子已回滚到版本: {factor_id} v{version_number}")
                return True
            else:
                logger.error(f"回滚因子失败: {factor_id}")
                return False
            
        except Exception as e:
            logger.error(f"回滚到版本失败: {e}")
            return False
    
    def get_version_statistics(self, factor_id: str) -> Dict[str, Any]:
        """
        获取版本统计信息
        
        Args:
            factor_id: 因子ID
            
        Returns:
            Dict[str, Any]: 统计信息
        """
        if factor_id not in self.version_history:
            return {}
        
        try:
            versions = self.list_versions(factor_id)
            
            if not versions:
                return {}
            
            # 基本统计
            stats = {
                'total_versions': len(versions),
                'first_version': versions[-1]['version_number'],
                'latest_version': versions[0]['version_number'],
                'version_timeline': []
            }
            
            # 版本时间线
            for version in versions:
                stats['version_timeline'].append({
                    'version': version['version_number'],
                    'created_time': version['created_time'],
                    'notes': version['version_notes']
                })
            
            # 数据变化统计
            if len(versions) > 1:
                data_changes = []
                for i in range(len(versions) - 1):
                    v1 = versions[i]
                    v2 = versions[i + 1]
                    
                    # 比较相邻版本的数据哈希
                    if v1['data_hash'] != v2['data_hash']:
                        data_changes.append({
                            'from_version': v2['version_number'],
                            'to_version': v1['version_number'],
                            'change_type': 'data_modified'
                        })
                    else:
                        data_changes.append({
                            'from_version': v2['version_number'],
                            'to_version': v1['version_number'],
                            'change_type': 'metadata_only'
                        })
                
                stats['data_changes'] = data_changes
            
            return stats
            
        except Exception as e:
            logger.error(f"获取版本统计失败: {e}")
            raise
    
    def cleanup_old_versions(self, factor_id: str, keep_count: int = 10) -> bool:
        """
        清理旧版本
        
        Args:
            factor_id: 因子ID
            keep_count: 保留的版本数量
            
        Returns:
            bool: 是否成功
        """
        if factor_id not in self.version_history:
            return True
        
        try:
            versions = self.list_versions(factor_id)
            
            if len(versions) <= keep_count:
                return True
            
            # 保留最新的keep_count个版本
            versions_to_keep = versions[:keep_count]
            versions_to_delete = versions[keep_count:]
            
            # 删除旧版本数据文件
            for version in versions_to_delete:
                version_data_file = self.version_history_path / f"{factor_id}_{version['version_number']}.pkl"
                if version_data_file.exists():
                    version_data_file.unlink()
            
            # 更新版本历史
            self.version_history[factor_id] = {
                v['version_number']: v for v in versions_to_keep
            }
            
            self._save_version_history()
            
            logger.info(f"已清理 {len(versions_to_delete)} 个旧版本，保留 {keep_count} 个版本")
            return True
            
        except Exception as e:
            logger.error(f"清理旧版本失败: {e}")
            return False
    
    def _generate_version_number(self, factor_id: str) -> str:
        """生成版本号"""
        if factor_id not in self.version_history:
            return "1.0.0"
        
        # 获取当前最高版本号
        versions = list(self.version_history[factor_id].keys())
        if not versions:
            return "1.0.0"
        
        # 解析版本号并递增
        latest_version = max(versions, key=self._parse_version)
        major, minor, patch = self._parse_version(latest_version)
        
        # 递增修订版本号
        return f"{major}.{minor}.{patch + 1}"
    
    def _parse_version(self, version_str: str) -> Tuple[int, int, int]:
        """解析版本号"""
        try:
            parts = version_str.split('.')
            major = int(parts[0]) if len(parts) > 0 else 0
            minor = int(parts[1]) if len(parts) > 1 else 0
            patch = int(parts[2]) if len(parts) > 2 else 0
            return major, minor, patch
        except:
            return 0, 0, 0
    
    def _calculate_data_hash(self, data: pd.DataFrame) -> str:
        """计算数据哈希"""
        # 使用数据的字符串表示计算哈希
        data_str = data.to_string()
        return hashlib.md5(data_str.encode()).hexdigest()
    
    def _compare_data(self, data1: pd.DataFrame, data2: pd.DataFrame) -> Dict[str, Any]:
        """比较两个数据框"""
        comparison = {}
        
        # 形状比较
        comparison['shape_changed'] = data1.shape != data2.shape
        comparison['shape1'] = data1.shape
        comparison['shape2'] = data2.shape
        
        # 列比较
        cols1 = set(data1.columns)
        cols2 = set(data2.columns)
        comparison['columns_added'] = list(cols2 - cols1)
        comparison['columns_removed'] = list(cols1 - cols2)
        comparison['columns_common'] = list(cols1 & cols2)
        
        # 数据值比较（简化实现）
        if data1.shape == data2.shape and list(data1.columns) == list(data2.columns):
            # 计算差异
            diff = (data1 != data2).sum().sum()
            total_cells = data1.size
            comparison['data_difference_ratio'] = diff / total_cells if total_cells > 0 else 0.0
        else:
            comparison['data_difference_ratio'] = 1.0
        
        return comparison
    
    def _compare_metadata(self, metadata1: Dict, metadata2: Dict) -> Dict[str, Any]:
        """比较两个元数据"""
        comparison = {}
        
        # 关键字段比较
        key_fields = ['version_notes', 'data_shape', 'data_columns']
        
        for field in key_fields:
            if field in metadata1 and field in metadata2:
                comparison[field + '_changed'] = metadata1[field] != metadata2[field]
                comparison[field + '_1'] = metadata1[field]
                comparison[field + '_2'] = metadata2[field]
        
        # 评估结果比较（如果有）
        eval1 = metadata1.get('metadata_snapshot', {}).get('evaluation_results', {})
        eval2 = metadata2.get('metadata_snapshot', {}).get('evaluation_results', {})
        
        if eval1 and eval2:
            # 比较关键评估指标
            key_metrics = ['ic_mean', 'ic_ir', 'comprehensive_score']
            for metric in key_metrics:
                if metric in eval1 and metric in eval2:
                    val1 = eval1[metric]
                    val2 = eval2[metric]
                    comparison[f'eval_{metric}_changed'] = val1 != val2
                    comparison[f'eval_{metric}_1'] = val1
                    comparison[f'eval_{metric}_2'] = val2
        
        return comparison
    
    def _summarize_changes(self, comparison: Dict) -> str:
        """总结变化"""
        data_comp = comparison['data_comparison']
        meta_comp = comparison['metadata_comparison']
        
        changes = []
        
        if data_comp.get('shape_changed', False):
            changes.append("数据形状发生变化")
        
        if data_comp.get('columns_added'):
            changes.append(f"添加了 {len(data_comp['columns_added'])} 列")
        
        if data_comp.get('columns_removed'):
            changes.append(f"删除了 {len(data_comp['columns_removed'])} 列")
        
        if data_comp.get('data_difference_ratio', 0) > 0.1:
            changes.append("数据值发生显著变化")
        
        # 检查元数据变化
        for key, value in meta_comp.items():
            if key.endswith('_changed') and value:
                field = key.replace('_changed', '')
                changes.append(f"{field} 发生变化")
        
        if not changes:
            return "无明显变化"
        
        return "; ".join(changes)

# 全局实例
factor_version_control = FactorVersionControl()