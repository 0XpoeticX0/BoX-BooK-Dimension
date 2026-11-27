import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'screens/home_screen.dart';

List<CameraDescription> cameras = [];

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  try {
    cameras = await availableCameras();
  } catch (e) {
    debugPrint('Error discovering cameras: $e');
  }
  runApp(BoxDimensionApp(cameras: cameras));
}

class BoxDimensionApp extends StatelessWidget {
  final List<CameraDescription> cameras;
  const BoxDimensionApp({super.key, this.cameras = const []});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'BoxDim',
      debugShowCheckedModeBanner: false,
      themeMode: ThemeMode.dark,
      darkTheme: ThemeData(
        useMaterial3: true,
        brightness: Brightness.dark,
        scaffoldBackgroundColor: const Color(0xFF0C0D0F),
        colorScheme: const ColorScheme.dark(
          primary: Color(0xFFFF5500), // International Safety Orange
          secondary: Color(0xFF8E9299),
          surface: Color(0xFF141619),
          onSurface: Color(0xFFF4F4F6),
        ),
        appBarTheme: const AppBarTheme(
          backgroundColor: Color(0xFF141619),
          elevation: 0,
          scrolledUnderElevation: 0,
          titleTextStyle: TextStyle(
            fontSize: 15,
            fontWeight: FontWeight.w700,
            letterSpacing: -0.5,
            color: Color(0xFFF4F4F6),
          ),
        ),
        cardTheme: CardThemeData(
          color: const Color(0xFF141619),
          elevation: 0,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(12),
            side: const BorderSide(color: Color(0xFF26292E), width: 1),
          ),
        ),
      ),
      home: HomeScreen(cameras: cameras),
    );
  }
}
