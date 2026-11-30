package com.boxdim.parcel3d.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

val ParcelBlue = Color(0xFF1565C0)
val ParcelBlueLight = Color(0xFFE3F2FD)
val ParcelBlueAccent = Color(0xFF0288D1)
val ParcelBg = Color(0xFFF7F9FC)
val ParcelSurface = Color(0xFFFFFFFF)
val ParcelSuccess = Color(0xFF1B873F)
val ParcelWarning = Color(0xFFB26A00)
val ParcelError = Color(0xFFC62828)

private val LightColors = lightColorScheme(
    primary = ParcelBlue,
    onPrimary = Color.White,
    primaryContainer = ParcelBlueLight,
    onPrimaryContainer = ParcelBlue,
    secondary = ParcelBlueAccent,
    onSecondary = Color.White,
    background = ParcelBg,
    onBackground = Color(0xFF101828),
    surface = ParcelSurface,
    onSurface = Color(0xFF101828),
    surfaceVariant = Color(0xFFEEF2F6),
    onSurfaceVariant = Color(0xFF475467),
    error = ParcelError
)

private val ParcelTypography = Typography(
    headlineMedium = TextStyle(fontSize = 24.sp, fontWeight = FontWeight.Bold, letterSpacing = (-0.3).sp),
    titleLarge = TextStyle(fontSize = 19.sp, fontWeight = FontWeight.SemiBold),
    titleMedium = TextStyle(fontSize = 16.sp, fontWeight = FontWeight.SemiBold),
    bodyMedium = TextStyle(fontSize = 14.sp, lineHeight = 20.sp),
    labelMedium = TextStyle(fontSize = 12.sp, fontWeight = FontWeight.Medium)
)

@Composable
fun Parcel3DTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = LightColors,
        typography = ParcelTypography,
        content = content
    )
}
