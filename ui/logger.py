"""
用户操作日志记录器
"""

import json
import os
import logging
from typing import Dict, List, Optional, Any, Union
from datetime import datetime
from pathlib import Path
import socket
import uuid

logger = logging.getLogger(__name__)

class UserActionLogger:
    """用户操作日志记录器"""
    
    def __init__(self, log_dir: str = "logs"):
        """
        初始化日志记录器
        
        Args:
            log_dir: 日志目录路径
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # 获取主机信息
        self.hostname = socket.gethostname()
        self.session_id = str(uuid.uuid4())
        
        # 日志文件
        self.log_file = self.log_dir / f"action_log_{datetime.now().strftime('%Y%m%d')}.json"
        
        # 内存缓存（避免频繁IO）
        self.log_cache: List[Dict] = []
        self.cache_size = 100  # 缓存条数
        
    def log_action(self, action_type: str, description: str, 
                   user: str = "default", metadata: Optional[Dict] = None,
                   level: str = "INFO") -> bool:
        """
        记录用户操作
        
        Args:
            action_type: 操作类型
            description: 操作描述
            user: 用户名
            metadata: 附加元数据
            level: 日志级别
            
        Returns:
            bool: 是否成功
        """
        try:
            # 创建日志记录
            log_entry = {
                'timestamp': datetime.now().isoformat(),
                'session_id': self.session_id,
                'action_type': action_type,
                'description': description,
                'user': user,
                'hostname': self.hostname,
                'level': level,
                'metadata': metadata or {}
            }
            
            # 添加到缓存
            self.log_cache.append(log_entry)
            
            # 如果缓存达到阈值，写入文件
            if len(self.log_cache) >= self.cache_size:
                self._flush_cache()
                
            # 同时记录到系统日志
            log_message = f"用户操作: {user} - {action_type} - {description}"
            if level == "ERROR":
                logger.error(log_message)
            elif level == "WARNING":
                logger.warning(log_message)
            else:
                logger.info(log_message)
                
            return True
            
        except Exception as e:
            logger.error(f"记录操作日志失败: {e}")
            return False
    
    def log_project_creation(self, project_name: str, user: str = "default") -> bool:
        """记录项目创建操作"""
        return self.log_action(
            action_type="PROJECT_CREATE",
            description=f"创建项目: {project_name}",
            user=user,
            metadata={"project_name": project_name}
        )
    
    def log_project_load(self, project_name: str, user: str = "default") -> bool:
        """记录项目加载操作"""
        return self.log_action(
            action_type="PROJECT_LOAD",
            description=f"加载项目: {project_name}",
            user=user,
            metadata={"project_name": project_name}
        )
    
    def log_project_save(self, project_name: str, user: str = "default") -> bool:
        """记录项目保存操作"""
        return self.log_action(
            action_type="PROJECT_SAVE",
            description=f"保存项目: {project_name}",
            user=user,
            metadata={"project_name": project_name}
        )
    
    def log_factor_analysis(self, factor_name: str, analysis_type: str, 
                           user: str = "default") -> bool:
        """记录因子分析操作"""
        return self.log_action(
            action_type="FACTOR_ANALYSIS",
            description=f"执行因子分析: {factor_name} - {analysis_type}",
            user=user,
            metadata={"factor_name": factor_name, "analysis_type": analysis_type}
        )
    
    def log_backtest(self, strategy_name: str, symbols: List[str], 
                    user: str = "default") -> bool:
        """记录回测操作"""
        return self.log_action(
            action_type="BACKTEST",
            description=f"执行回测: {strategy_name} - {len(symbols)}个标的",
            user=user,
            metadata={"strategy_name": strategy_name, "symbols": symbols}
        )
    
    def log_report_generation(self, report_type: str, user: str = "default") -> bool:
        """记录报告生成操作"""
        return self.log_action(
            action_type="REPORT_GENERATE",
            description=f"生成报告: {report_type}",
            user=user,
            metadata={"report_type": report_type}
        )
    
    def log_error(self, error_type: str, error_message: str, 
                 user: str = "default", metadata: Optional[Dict] = None) -> bool:
        """记录错误操作"""
        return self.log_action(
            action_type="ERROR",
            description=f"错误: {error_type} - {error_message}",
            user=user,
            metadata=metadata or {},
            level="ERROR"
        )
    
    def get_logs(self, start_date: Optional[str] = None, 
                end_date: Optional[str] = None,
                action_type: Optional[str] = None,
                user: Optional[str] = None,
                limit: int = 1000) -> List[Dict]:
        """
        获取日志记录
        
        Args:
            start_date: 开始日期 (YYYY-MM-DD)
            end_date: 结束日期 (YYYY-MM-DD)
            action_type: 操作类型过滤
            user: 用户过滤
            limit: 返回条数限制
            
        Returns:
            List[Dict]: 日志记录列表
        """
        try:
            # 确保缓存写入文件
            self._flush_cache()
            
            # 读取所有日志文件
            all_logs = []
            log_files = sorted(self.log_dir.glob("action_log_*.json"))
            
            for log_file in log_files:
                if log_file.exists():
                    with open(log_file, 'r', encoding='utf-8') as f:
                        file_logs = json.load(f)
                        all_logs.extend(file_logs)
            
            # 过滤日志
            filtered_logs = []
            for log_entry in all_logs:
                # 日期过滤
                if start_date:
                    log_date = log_entry['timestamp'][:10]
                    if log_date < start_date:
                        continue
                
                if end_date:
                    log_date = log_entry['timestamp'][:10]
                    if log_date > end_date:
                        continue
                
                # 操作类型过滤
                if action_type and log_entry['action_type'] != action_type:
                    continue
                
                # 用户过滤
                if user and log_entry['user'] != user:
                    continue
                
                filtered_logs.append(log_entry)
            
            # 按时间倒序排序并限制数量
            filtered_logs.sort(key=lambda x: x['timestamp'], reverse=True)
            return filtered_logs[:limit]
            
        except Exception as e:
            logger.error(f"获取日志记录失败: {e}")
            return []
    
    def get_statistics(self, start_date: Optional[str] = None,
                      end_date: Optional[str] = None) -> Dict[str, Any]:
        """
        获取日志统计信息
        
        Args:
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            Dict: 统计信息
        """
        logs = self.get_logs(start_date, end_date)
        
        if not logs:
            return {}
        
        # 基础统计
        total_actions = len(logs)
        unique_users = len(set(log['user'] for log in logs))
        
        # 按操作类型统计
        action_counts = {}
        for log in logs:
            action_type = log['action_type']
            action_counts[action_type] = action_counts.get(action_type, 0) + 1
        
        # 按用户统计
        user_counts = {}
        for log in logs:
            user = log['user']
            user_counts[user] = user_counts.get(user, 0) + 1
        
        # 时间范围
        timestamps = [log['timestamp'] for log in logs]
        first_action = min(timestamps) if timestamps else None
        last_action = max(timestamps) if timestamps else None
        
        return {
            'total_actions': total_actions,
            'unique_users': unique_users,
            'action_counts': action_counts,
            'user_counts': user_counts,
            'first_action': first_action,
            'last_action': last_action,
            'time_range': {
                'start': start_date,
                'end': end_date
            }
        }
    
    def export_logs(self, export_path: str, format: str = "json",
                   start_date: Optional[str] = None,
                   end_date: Optional[str] = None) -> bool:
        """
        导出日志记录
        
        Args:
            export_path: 导出路径
            format: 导出格式 (json, csv)
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            bool: 是否成功
        """
        try:
            logs = self.get_logs(start_date, end_date)
            
            if format == "json":
                with open(export_path, 'w', encoding='utf-8') as f:
                    json.dump(logs, f, indent=2, ensure_ascii=False)
            
            elif format == "csv":
                import csv
                
                with open(export_path, 'w', encoding='utf-8', newline='') as f:
                    writer = csv.writer(f)
                    # 写入表头
                    writer.writerow(['timestamp', 'user', 'action_type', 'description', 'level'])
                    
                    # 写入数据
                    for log in logs:
                        writer.writerow([
                            log['timestamp'],
                            log['user'],
                            log['action_type'],
                            log['description'],
                            log.get('level', 'INFO')
                        ])
            
            else:
                raise ValueError(f"不支持的导出格式: {format}")
            
            logger.info(f"日志导出成功: {export_path}")
            return True
            
        except Exception as e:
            logger.error(f"导出日志失败: {e}")
            return False
    
    def clear_logs(self, older_than_days: Optional[int] = None) -> bool:
        """
        清理日志记录
        
        Args:
            older_than_days: 清理多少天前的日志，None表示清理所有
            
        Returns:
            bool: 是否成功
        """
        try:
            if older_than_days is None:
                # 清理所有日志文件
                for log_file in self.log_dir.glob("action_log_*.json"):
                    log_file.unlink()
                self.log_cache.clear()
                logger.info("所有日志记录已清理")
            else:
                # 清理指定天数前的日志
                cutoff_date = datetime.now() - timedelta(days=older_than_days)
                
                for log_file in self.log_dir.glob("action_log_*.json"):
                    # 从文件名提取日期
                    file_date_str = log_file.stem.replace("action_log_", "")
                    try:
                        file_date = datetime.strptime(file_date_str, "%Y%m%d")
                        if file_date < cutoff_date:
                            log_file.unlink()
                    except ValueError:
                        continue
                
                logger.info(f"清理了{older_than_days}天前的日志记录")
            
            return True
            
        except Exception as e:
            logger.error(f"清理日志失败: {e}")
            return False
    
    def _flush_cache(self) -> None:
        """将缓存中的日志写入文件"""
        if not self.log_cache:
            return
            
        try:
            # 读取现有日志
            existing_logs = []
            if self.log_file.exists():
                with open(self.log_file, 'r', encoding='utf-8') as f:
                    existing_logs = json.load(f)
            
            # 合并日志
            existing_logs.extend(self.log_cache)
            
            # 保存日志
            with open(self.log_file, 'w', encoding='utf-8') as f:
                json.dump(existing_logs, f, indent=2, ensure_ascii=False)
            
            # 清空缓存
            self.log_cache.clear()
            
        except Exception as e:
            logger.error(f"写入日志文件失败: {e}")


# 全局日志记录器实例
global_logger = UserActionLogger()


def log_action(action_type: str, description: str, user: str = "default", 
               metadata: Optional[Dict] = None, level: str = "INFO") -> bool:
    """全局日志记录函数"""
    return global_logger.log_action(action_type, description, user, metadata, level)


def get_recent_logs(limit: int = 100) -> List[Dict]:
    """获取最近的日志记录"""
    return global_logger.get_logs(limit=limit)


def get_log_statistics() -> Dict[str, Any]:
    """获取日志统计信息"""
    return global_logger.get_statistics()