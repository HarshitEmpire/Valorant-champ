"""Liquipedia web scraper for Valorant team and player data"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
from typing import List, Dict, Optional
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LiquipediaScraper:
    """Scrape team and player data from Liquipedia"""
    
    BASE_URL = "https://liquipedia.net/valorant"
    HEADERS = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(self.HEADERS)
    
    def get_player_stats(self) -> pd.DataFrame:
        """
        Get statistics for all professional players
        
        Returns:
            DataFrame with player statistics
        """
        players = []
        try:
            url = f"{self.BASE_URL}/Portal:Players"
            response = self.session.get(url)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find player tables
            tables = soup.find_all('table', class_='wikitable')
            
            for table in tables:
                rows = table.find_all('tr')[1:]  # Skip header
                for row in rows[:100]:  # Limit to 100 players per table
                    player_data = self._parse_player_row(row)
                    if player_data:
                        players.append(player_data)
                    time.sleep(0.1)  # Rate limiting
            
            logger.info(f"Successfully scraped {len(players)} players from Liquipedia")
            return pd.DataFrame(players)
        
        except Exception as e:
            logger.error(f"Error scraping Liquipedia players: {e}")
            return pd.DataFrame()
    
    def _parse_player_row(self, row) -> Optional[Dict]:
        """
        Parse a player row from a table
        
        Args:
            row: BeautifulSoup tag containing player data
        
        Returns:
            Dictionary with player information
        """
        try:
            cells = row.find_all('td')
            if len(cells) < 2:
                return None
            
            player_info = {
                'name': cells[0].text.strip() if len(cells) > 0 else None,
                'team': cells[1].text.strip() if len(cells) > 1 else None,
                'agent': cells[2].text.strip() if len(cells) > 2 else None,
                'country': cells[3].text.strip() if len(cells) > 3 else None,
            }
            return player_info
        
        except Exception as e:
            logger.warning(f"Error parsing player row: {e}")
            return None
    
    def get_team_info(self, team_name: str) -> Dict:
        """
        Get information about a specific team
        
        Args:
            team_name: Name of the team
        
        Returns:
            Dictionary with team information
        """
        try:
            url = f"{self.BASE_URL}/{team_name}"
            response = self.session.get(url)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            team_info = {
                'name': team_name,
                'region': '',
                'founded': '',
                'coach': '',
                'players': [],
            }
            
            # Parse team information from infobox
            infobox = soup.find('div', class_='infobox')
            if infobox:
                rows = infobox.find_all('tr')
                for row in rows:
                    cells = row.find_all('td')
                    if len(cells) == 2:
                        label = cells[0].text.strip()
                        value = cells[1].text.strip()
                        if 'Region' in label:
                            team_info['region'] = value
                        elif 'Founded' in label:
                            team_info['founded'] = value
                        elif 'Coach' in label:
                            team_info['coach'] = value
            
            return team_info
        
        except Exception as e:
            logger.error(f"Error getting team info: {e}")
            return {}
    
    def get_tournament_results(self, tournament_id: str) -> List[Dict]:
        """
        Get results from a specific tournament
        
        Args:
            tournament_id: Tournament identifier
        
        Returns:
            List of match results
        """
        results = []
        try:
            url = f"{self.BASE_URL}/{tournament_id}"
            response = self.session.get(url)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find match results tables
            tables = soup.find_all('table', class_='wikitable')
            
            for table in tables:
                rows = table.find_all('tr')[1:]
                for row in rows:
                    match_data = self._parse_tournament_row(row)
                    if match_data:
                        results.append(match_data)
            
            logger.info(f"Successfully scraped {len(results)} tournament results")
            return results
        
        except Exception as e:
            logger.error(f"Error scraping tournament results: {e}")
            return []
    
    def _parse_tournament_row(self, row) -> Optional[Dict]:
        """
        Parse a tournament match row
        
        Args:
            row: BeautifulSoup tag containing match data
        
        Returns:
            Dictionary with match information
        """
        try:
            cells = row.find_all('td')
            if len(cells) < 3:
                return None
            
            match_info = {
                'team1': cells[0].text.strip() if len(cells) > 0 else None,
                'team2': cells[1].text.strip() if len(cells) > 1 else None,
                'score': cells[2].text.strip() if len(cells) > 2 else None,
            }
            return match_info
        
        except Exception as e:
            logger.warning(f"Error parsing tournament row: {e}")
            return None
