"""Business impact metrics calculation.

Translates MOS scores into business intelligence metrics including:
- Communication Clarity Index
- Meeting effectiveness
- Misunderstanding probability
- Cost estimates

Example:
    >>> from speech_quality.business.metrics import BusinessMetricsCalculator
    >>> calc = BusinessMetricsCalculator()
    >>> metrics = calc.calculate_all_metrics(mos_score=3.5)
"""

import structlog

from speech_quality.core.config import get_config

logger = structlog.get_logger()


class BusinessMetricsCalculator:
    """Calculate business impact metrics from MOS scores."""

    def __init__(self):
        """Initialize calculator with configuration."""
        self.config = get_config()
        self.business_config = self.config.business_metrics.business_metrics

    def _interpolate_mos_factor(self, mos_score: float, factor_map: dict[str, float]) -> float:
        """Interpolate factor based on MOS score.

        Args:
            mos_score: MOS score (1-5)
            factor_map: Dictionary with mos_X keys and float values

        Returns:
            Interpolated factor
        """
        # Extract MOS levels and values
        mos_levels = sorted(
            [float(k.split("_")[1]) for k in factor_map.keys() if k.startswith("mos_")]
        )
        values = [factor_map[f"mos_{int(m)}"] for m in mos_levels]

        # Clip to range
        mos_score = max(min(mos_score, 5.0), 1.0)

        # Find bounding levels
        for i in range(len(mos_levels) - 1):
            if mos_levels[i] <= mos_score <= mos_levels[i + 1]:
                # Linear interpolation
                lower_mos, upper_mos = mos_levels[i], mos_levels[i + 1]
                lower_val, upper_val = values[i], values[i + 1]

                t = (mos_score - lower_mos) / (upper_mos - lower_mos)
                return lower_val + t * (upper_val - lower_val)

        # If exact match
        return values[0] if mos_score <= mos_levels[0] else values[-1]

    def calculate_communication_clarity_index(self, mos_score: float) -> float:
        """Calculate Communication Clarity Index (0-100).

        Args:
            mos_score: MOS score (1-5)

        Returns:
            CCI score (0-100)

        Example:
            >>> calc = BusinessMetricsCalculator()
            >>> cci = calc.calculate_communication_clarity_index(4.2)
            >>> print(f"CCI: {cci:.1f}")
        """
        # Simplified calculation: linear scale from MOS
        # In production, this would combine multiple factors
        cci = ((mos_score - 1.0) / 4.0) * 100.0

        # Apply non-linear penalty for poor quality
        if mos_score < 3.0:
            penalty = (3.0 - mos_score) * 10
            cci = max(0, cci - penalty)

        return float(cci)

    def calculate_comprehension_rate(self, mos_score: float, snr_db: float = 30.0) -> float:
        """Calculate estimated comprehension rate.

        Args:
            mos_score: MOS score (1-5)
            snr_db: Signal-to-noise ratio in dB

        Returns:
            Comprehension rate (0-1)
        """
        comm_config = self.business_config["communication"]["comprehension_rate"]

        # Get base rate
        base_rate = comm_config["base_rate"]

        # Get MOS factor
        mos_factor = self._interpolate_mos_factor(mos_score, comm_config["mos_factor"])

        # Simplified SNR factor (would use more sophisticated mapping in production)
        if snr_db >= 30:
            snr_factor = 1.0
        elif snr_db >= 20:
            snr_factor = 0.98
        elif snr_db >= 15:
            snr_factor = 0.95
        elif snr_db >= 10:
            snr_factor = 0.85
        else:
            snr_factor = 0.70

        comprehension_rate = base_rate * mos_factor * snr_factor

        return float(min(1.0, max(0.0, comprehension_rate)))

    def calculate_misunderstanding_probability(self, mos_score: float) -> float:
        """Calculate probability of miscommunication.

        Args:
            mos_score: MOS score (1-5)

        Returns:
            Misunderstanding probability (0-1)
        """
        # Based on research-backed MOS to misunderstanding mapping
        if mos_score >= 4.5:
            return 0.05
        elif mos_score >= 4.0:
            return 0.10
        elif mos_score >= 3.5:
            return 0.20
        elif mos_score >= 3.0:
            return 0.30
        elif mos_score >= 2.5:
            return 0.45
        elif mos_score >= 2.0:
            return 0.60
        else:
            return 0.80

    def calculate_meeting_effectiveness(
        self, mos_score: float, duration_minutes: float = 60
    ) -> float:
        """Calculate effective meeting time percentage.

        Args:
            mos_score: MOS score (1-5)
            duration_minutes: Meeting duration

        Returns:
            Effective meeting time percentage (0-100)
        """
        prod_config = self.business_config["productivity"]["meeting_effectiveness"]

        base_effectiveness = prod_config["base_effectiveness"]

        # Audio quality factor
        audio_quality_factor = self._interpolate_mos_factor(
            mos_score, prod_config["audio_quality_factor"]
        )

        # Fatigue factor based on duration
        if duration_minutes <= 30:
            fatigue_factor = 1.0
        elif duration_minutes <= 60:
            fatigue_factor = 0.95
        else:
            fatigue_factor = 0.85

        effectiveness_pct = base_effectiveness * audio_quality_factor * fatigue_factor * 100

        return float(min(100.0, max(0.0, effectiveness_pct)))

    def calculate_rework_probability(self, cci: float) -> float:
        """Calculate probability of rework due to miscommunication.

        Args:
            cci: Communication Clarity Index (0-100)

        Returns:
            Rework probability (0-1)
        """
        prod_config = self.business_config["productivity"]["rework_probability"]
        base_rate = prod_config["base_rate"]

        # Determine multiplier based on CCI
        if cci >= 90:
            multiplier = 1.0
        elif cci >= 80:
            multiplier = 1.2
        elif cci >= 70:
            multiplier = 1.5
        elif cci >= 60:
            multiplier = 2.0
        else:
            multiplier = 3.0

        return float(min(1.0, base_rate * multiplier))

    def calculate_clarification_time(self, mos_score: float) -> float:
        """Calculate expected clarification time per hour.

        Args:
            mos_score: MOS score (1-5)

        Returns:
            Clarification time in minutes
        """
        prod_config = self.business_config["productivity"]["clarification_time"]
        base_time = prod_config["base_time_minutes"]

        # Additional time based on MOS
        if mos_score >= 4.5:
            additional = 0
        elif mos_score >= 4.0:
            additional = 3
        elif mos_score >= 3.0:
            additional = 8
        elif mos_score >= 2.0:
            additional = 15
        else:
            additional = 25

        return float(base_time + additional)

    def calculate_costs(
        self, mos_score: float, hourly_rate: float = 65.0, meeting_hours_per_week: float = 12.0
    ) -> dict[str, float]:
        """Calculate cost impacts.

        Args:
            mos_score: MOS score (1-5)
            hourly_rate: Employee hourly rate (USD)
            meeting_hours_per_week: Hours in remote meetings per week

        Returns:
            Dictionary of cost metrics
        """
        # Meeting effectiveness
        meeting_effectiveness_pct = self.calculate_meeting_effectiveness(mos_score)
        meeting_effectiveness = meeting_effectiveness_pct / 100.0

        # Productivity loss per hour
        productivity_loss_per_hour = hourly_rate * (1 - meeting_effectiveness)

        # Rework costs
        cci = self.calculate_communication_clarity_index(mos_score)
        rework_probability = self.calculate_rework_probability(cci)
        average_rework_hours = 4.0  # Typical rework time
        rework_cost_per_incident = rework_probability * average_rework_hours * hourly_rate

        # Annual cost per employee
        working_weeks_per_year = 48
        remote_meeting_percentage = 0.70
        weekly_remote_hours = meeting_hours_per_week * remote_meeting_percentage
        annual_hours = weekly_remote_hours * working_weeks_per_year
        annual_cost = annual_hours * productivity_loss_per_hour

        return {
            "productivity_cost_per_hour": float(productivity_loss_per_hour),
            "rework_cost_per_incident": float(rework_cost_per_incident),
            "annual_cost_per_employee": float(annual_cost),
        }

    def calculate_cognitive_load_index(self, mos_score: float) -> float:
        """Calculate cognitive load index (0-100).

        Args:
            mos_score: MOS score (1-5)

        Returns:
            Cognitive load index (0-100)
        """
        base_load = 20.0  # Normal conversation

        # Additional load based on MOS
        if mos_score >= 4.5:
            additional_load = 0
        elif mos_score >= 4.0:
            additional_load = 10
        elif mos_score >= 3.0:
            additional_load = 30
        elif mos_score >= 2.0:
            additional_load = 50
        else:
            additional_load = 70

        return float(min(100.0, base_load + additional_load))

    def calculate_frustration_likelihood(self, mos_score: float) -> float:
        """Calculate frustration likelihood (0-1).

        Args:
            mos_score: MOS score (1-5)

        Returns:
            Frustration likelihood (0-1)
        """
        base_frustration = 0.05

        # MOS impact on frustration
        if mos_score >= 4.0:
            frustration = base_frustration
        elif mos_score >= 3.0:
            frustration = 0.15
        elif mos_score >= 2.0:
            frustration = 0.35
        else:
            frustration = 0.60

        return float(frustration)

    def calculate_all_metrics(
        self, mos_score: float, hourly_rate: float = 65.0, snr_db: float = 30.0
    ) -> dict[str, float]:
        """Calculate all business metrics.

        Args:
            mos_score: MOS score (1-5)
            hourly_rate: Employee hourly rate
            snr_db: Signal-to-noise ratio

        Returns:
            Dictionary with all metrics

        Example:
            >>> calc = BusinessMetricsCalculator()
            >>> metrics = calc.calculate_all_metrics(mos_score=3.5)
            >>> print(f"Annual cost: ${metrics['annual_cost_per_employee']:,.2f}")
        """
        cci = self.calculate_communication_clarity_index(mos_score)

        metrics = {
            "communication_clarity_index": cci,
            "estimated_comprehension_rate": self.calculate_comprehension_rate(mos_score, snr_db),
            "misunderstanding_probability": self.calculate_misunderstanding_probability(mos_score),
            "effective_meeting_time_pct": self.calculate_meeting_effectiveness(mos_score),
            "rework_probability": self.calculate_rework_probability(cci),
            "clarification_time_sec": self.calculate_clarification_time(mos_score) * 60,
            "cognitive_load_index": self.calculate_cognitive_load_index(mos_score),
            "frustration_likelihood": self.calculate_frustration_likelihood(mos_score),
        }

        # Add cost metrics
        metrics.update(self.calculate_costs(mos_score, hourly_rate))

        logger.debug("business_metrics_calculated", mos_score=mos_score, cci=cci)

        return metrics
