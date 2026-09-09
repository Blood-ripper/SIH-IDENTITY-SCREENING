import React from 'react';
import { SafeAreaView, StatusBar, StyleSheet } from 'react-native';
import ScreeningScreen from './src/screens/ScreeningScreen';

export default function App() {
  return (
    <SafeAreaView style={styles.container}>
      <StatusBar barStyle="light-content" backgroundColor="#070E1E" />
      <ScreeningScreen />
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#070E1E',
  },
});
