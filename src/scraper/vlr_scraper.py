"""VLR.gg web scraper for Valorant match data"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
from typing import List, Dict, Optional
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VLRScraper:
    """Scrape match data from VLR.gg"""
    
    BASE_URL = "https://www.vlr.gg"
    HEADERS = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(self.HEADERS)
    
    def get_matches(self, limit: int = 100, region: Optional[str] = None) -> List[Dict]:
        """
        Scrape recent matches from VLR.gg
        
        Args:
            limit: Maximum number of matches to scrape
            region: Optional region filter (e.g., 'na', 'eu', 'apac')
        
        Returns:
            List of match dictionaries with details
        """
        matches = []
        try:
            url = f"{self.BASE_URL}/matches"
            response = self.session.get(url)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            match_rows = soup.find_all('tr', class_='vm-stats-table-row')
            
            for i, row in enumerate(match_rows[:limit]):
                if i % 10 == 0:
                    time.sleep(1)  # Rate limiting
                
                match_data = self._parse_match_row(row)
                if match_data:
                    matches.append(match_data)
            
            logger.info(f"Successfully scraped {len(matches)} matches from VLR.gg")
        
        except Exception as e:
            logger.error(f"Error scraping VLR.gg: {e}")
        
        return matches
    
    def _parse_match_row(self, row) -> Optional[Dict]:
        """
        Parse a single match row from the HTML
        
        Args:
            row: BeautifulSoup tag containing match data
        
        Returns:
            Dictionary with match information
        """
        try:
            cells = row.find_all('td')
            if len(cells) < 4:
                return None
            
            match_info = {
                'date': cells[0].text.strip() if len(cells) > 0 else None,
                'team1': cells[1].text.strip() if len(cells) > 1 else None,
                'team2': cells[2].text.strip() if len(cells) > 2 else None,
                'result': cells[3].text.strip() if len(cells) > 3 else None,
                'tournament': cells[4].text.strip() if len(cells) > 4 else None,
            }
            return match_info
        
        except Exception as e:
            logger.warning(f"Error parsing match row: {e}")
            return None
    
    def get_team_stats(self, team_id: str) -> Dict:
        """
        Get statistics for a specific team
        
        Args:
            team_id: VLR team ID
        
        Returns:
            Dictionary with team statistics
        """
        try:
            url = f"{self.BASE_URL}/team/{team_id}"
            response = self.session.get(url)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            team_stats = {
                'team_id': team_id,
                'wins': 0,
                'losses': 0,
                'avg_rounds_won': 0,
            }
            
            # Parse team statistics from HTML
            # This is a simplified example
            stat_elements = soup.find_all('div', class_='stat')
            for elem in stat_elements:
                text = elem.text.strip()
                if 'Win' in text:
                    team_stats['wins'] = int(''.join(filter(str.isdigit, text)))
            
            return team_stats
        
        except Exception as e:
            logger.error(f"Error getting team stats: {e}")
            return {}
    
    def get_player_stats(self, player_id: str) -> Dict:
        """
        Get statistics for a specific player
        
        Args:
            player_id: VLR player ID
        
        Returns:
            Dictionary with player statistics
        """
        try:
            url = f"{self.BASE_URL}/player/{player_id}"
            response = self.session.get(url)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            player_stats = {
                'player_id': player_id,
                'avg_rating': 0,
                'kd_ratio': 0,
                'matches_played': 0,
            }
            
            # Parse player statistics from HTML
            stat_elements = soup.find_all('div', class_='stat')
            for elem in stat_elements:
                text = elem.text.strip()
                if 'Rating' in text:
                    player_stats['avg_rating'] = float(''.join(filter(str.isdigit, text)))
            
            return player_stats
        
        except Exception as e:
            logger.error(f"Error getting player stats: {e}")
            return {}
